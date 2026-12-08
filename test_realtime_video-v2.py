"""
test_realtime_video-v2.py

実動画 (.mp4 / .MOV) または Webカメラ映像を入力とし、
YOLO11m-pose + 学習済み重み (Link1 & Link2+3) を用いて
リアルタイムで自転車の骨格検出・物理キー変換・危険予兆警告オーバーレイ表示を行う実稼働テストスクリプト。
- YOLOモデル: yolo11m-pose.pt
- 推論解像度: imgsz=1280 (追従カメラでのサイクリスト検出性能を向上)
- 危険予兆閾値: threshold_m=0.3m (0.3m以上の右方向逸脱でアラート表示)
- 感度ゲイン補正 (1.5倍) 対応
"""

import os
import math
import cv2
import numpy as np
import torch
import torch.nn as nn
from collections import deque

try:
    from ultralytics import YOLO
    HAS_YOLO = True
except ImportError:
    HAS_YOLO = False


class PoseToIMUMapper(nn.Module):
    def __init__(self, in_dim=51, out_dim=6, hidden_dims=[128, 64], dropout=0.2):
        super().__init__()
        layers = []
        d = in_dim
        for h in hidden_dims:
            layers += [nn.Linear(d, h), nn.ReLU(), nn.Dropout(dropout)]
            d = h
        layers.append(nn.Linear(d, out_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


def normalize_kp(kp: np.ndarray, conf_th: float = 0.25) -> np.ndarray:
    xy = kp[:, :2]
    conf = kp[:, 2:]
    valid = conf > conf_th

    if not np.any(valid):
        return np.zeros((51,), dtype=np.float32)

    valid_xy = np.where(valid, xy, np.nan)
    xmin = np.nanmin(valid_xy[:, 0])
    xmax = np.nanmax(valid_xy[:, 0])
    ymin = np.nanmin(valid_xy[:, 1])
    ymax = np.nanmax(valid_xy[:, 1])

    w = max(xmax - xmin, 1e-6)
    h = max(ymax - ymin, 1e-6)

    cx = np.nan_to_num((xy[:, 0] - xmin) / w - 0.5)
    cy = np.nan_to_num((xy[:, 1] - ymin) / h - 0.5)

    norm_kp = np.concatenate([cx[:, None], cy[:, None], conf], axis=1)
    return norm_kp.flatten().astype(np.float32)


class Link1IMUEstimator:
    def __init__(self, model_path="output/link1/link1_pose_to_imu.pt", device=None, gain=1.5):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.gain = gain
        self.model = PoseToIMUMapper(in_dim=51, out_dim=6).to(self.device)

        if os.path.exists(model_path):
            self.model.load_state_dict(torch.load(model_path, map_location=self.device))
            print(f"[Link1] 学習済みモデルをロード: {model_path}")
        else:
            print(f"[Link1] ⚠️ 重みファイルが見つかりません ({model_path})。初期化重みで動作します。")
        self.model.eval()

    def estimate(self, keypoints_17x3: np.ndarray) -> dict:
        norm_feat = normalize_kp(keypoints_17x3)
        x_tensor = torch.from_numpy(norm_feat[None, :]).to(self.device)

        with torch.no_grad():
            out = self.model(x_tensor).cpu().numpy()[0]

        l_sh, r_sh = keypoints_17x3[5], keypoints_17x3[6]
        dx = r_sh[0] - l_sh[0]
        dy = r_sh[1] - l_sh[1]
        shoulder_tilt = math.atan2(dy, dx) if dx != 0 else 0.0

        roll_pred = float(out[0]) * self.gain
        yaw_sin, yaw_cos = float(out[1]), float(out[2])
        yaw_deg = float(np.rad2deg(np.arctan2(yaw_sin, yaw_cos)) % 360.0)
        ax_pred = float(out[3])
        ay_pred = float(out[4]) * self.gain + math.sin(shoulder_tilt) * 2.0
        az_pred = float(out[5])

        return {
            "roll": roll_pred,
            "yaw": yaw_deg,
            "Ax": ax_pred,
            "Ay": ay_pred,
            "Az": az_pred,
        }


class TransformerPredictor(nn.Module):
    def __init__(self, in_dim=5, d_model=64, n_layers=2, n_heads=4, past_frames=25, future_frames=5, dropout=0.1):
        super().__init__()
        self.input_proj = nn.Linear(in_dim, d_model)
        self.pos_emb = nn.Parameter(torch.randn(1, past_frames, d_model) * 0.02)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=d_model * 4, dropout=dropout, batch_first=True
        )
        self.encoder = nn.TransformerEncoder(enc_layer, n_layers)
        self.head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model),
            nn.ReLU(),
            nn.Linear(d_model, future_frames),
        )

    def forward(self, x):
        h = self.input_proj(x) + self.pos_emb[:, :x.size(1)]
        h = self.encoder(h)
        return self.head(h.mean(dim=1))


class IntegratedDeviationWarner:
    def __init__(self, model_path="output/model/best_model.pt", past_frames=25, future_frames=5, threshold_m=0.3, device=None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.past_frames = past_frames
        self.future_frames = future_frames
        self.threshold_m = threshold_m
        self.buffer = deque(maxlen=past_frames)

        self.model = TransformerPredictor(
            in_dim=5, d_model=64, n_layers=2, n_heads=4,
            past_frames=past_frames, future_frames=future_frames
        ).to(self.device)

        if os.path.exists(model_path):
            self.model.load_state_dict(torch.load(model_path, map_location=self.device, weights_only=True))
            print(f"[Link2+3] 学習済みモデルをロード: {model_path}")
        else:
            print(f"[Link2+3] ⚠️ 重みファイルが見つかりません ({model_path})。初期化重みで動作します。")
        self.model.eval()

    def update(self, d_native: float, d_dot: float, imu_dict: dict, speed: float = 3.5) -> dict:
        feat_vector = [float(d_native), float(d_dot), float(imu_dict["Ay"]), float(speed), float(imu_dict["yaw"])]
        self.buffer.append(feat_vector)

        if len(self.buffer) < self.past_frames:
            return {
                "ready": False,
                "predicted_dev_m": 0.0,
                "warn": False,
                "message": f"バッファ蓄積中 ({len(self.buffer)}/{self.past_frames})"
            }

        seq = np.array(self.buffer, dtype=np.float32)
        x_tensor = torch.from_numpy(seq[None, ...]).to(self.device)

        with torch.no_grad():
            future_pred = self.model(x_tensor).cpu().numpy()[0]

        rel_dev_max = float(future_pred.max())
        is_warn = rel_dev_max >= self.threshold_m

        return {
            "ready": True,
            "current_d_m": round(d_native, 3),
            "predicted_dev_m": round(rel_dev_max, 3),
            "warn": is_warn,
            "message": f"🚨 【警告】右側へ {self.threshold_m}m 以上の危険逸脱を予測！" if is_warn else "✅ 正常走行区間"
        }


SKELETON_CONNECTIONS = [
    (5, 6), (5, 7), (7, 9), (6, 8), (8, 10),
    (5, 11), (6, 12), (11, 12),
    (11, 13), (13, 15), (12, 14), (14, 16)
]


def draw_hud(frame, keypoints, imu_info, warn_info, frame_count, fps=10.0, bbox=None):
    h, w, _ = frame.shape

    if keypoints is not None:
        for pt in keypoints:
            x, y, conf = int(pt[0]), int(pt[1]), pt[2]
            if conf > 0.2:
                cv2.circle(frame, (x, y), 4, (0, 255, 255), -1)

        for p1_idx, p2_idx in SKELETON_CONNECTIONS:
            if p1_idx < len(keypoints) and p2_idx < len(keypoints):
                pt1, pt2 = keypoints[p1_idx], keypoints[p2_idx]
                if pt1[2] > 0.2 and pt2[2] > 0.2:
                    cv2.line(frame, (int(pt1[0]), int(pt1[1])), (int(pt2[0]), int(pt2[1])), (0, 255, 0), 2)

    if bbox is not None:
        x1, y1, x2, y2 = map(int, bbox)
        color = (0, 0, 255) if warn_info.get("warn", False) else (255, 200, 0)
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        cv2.putText(frame, "Cyclist", (x1, max(y1 - 10, 20)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

    is_warn = warn_info.get("warn", False)
    is_ready = warn_info.get("ready", False)

    bar_color = (0, 0, 220) if is_warn else ((0, 180, 0) if is_ready else (100, 100, 100))
    cv2.rectangle(frame, (0, 0), (w, 60), bar_color, -1)

    t_sec = round(frame_count / fps, 1)

    if is_warn:
        status_text = f"DANGER WARNING! Right departure predicted: +{warn_info['predicted_dev_m']}m"
    elif is_ready:
        status_text = f"NORMAL TRACKING | Pred Dev: +{warn_info['predicted_dev_m']}m"
    else:
        status_text = "BUFFERING (Collecting 2.5s trajectory...)"

    cv2.putText(frame, status_text, (20, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2)

    panel_w, panel_h = 280, 130
    px1, py1 = w - panel_w - 10, 70
    cv2.rectangle(frame, (px1, py1), (px1 + panel_w, py1 + panel_h), (0, 0, 0), -1)
    cv2.rectangle(frame, (px1, py1), (px1 + panel_w, py1 + panel_h), (255, 255, 255), 1)

    cv2.putText(frame, f"Time : {t_sec:4.1f} s", (px1 + 15, py1 + 30), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1)
    cv2.putText(frame, f"Ay (Lat Acc) : {imu_info.get('Ay', 0.0):+5.2f} m/s^2", (px1 + 15, py1 + 60), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 1)
    cv2.putText(frame, f"Yaw Angle   : {imu_info.get('yaw', 0.0):+5.1f} deg", (px1 + 15, py1 + 90), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 0), 1)

    return frame


def process_video_stream(
    video_path="input_video.mp4",
    output_path="output/annotated_test_output.mp4",
    link1_weights="output/link1/link1_pose_to_imu.pt",
    link23_weights="output/model/best_model.pt",
    yolo_model_path="yolo11m-pose.pt",
    threshold_m=0.3,
    imgsz=1280,
    save_output=True,
    show_gui=False,
):
    print("=" * 75)
    print(f"      実稼働テスト: リアルタイム危険予兆検知 (OpenCV + YOLO11m-pose, 閾値={threshold_m}m)")
    print("=" * 75)

    link1 = Link1IMUEstimator(model_path=link1_weights)
    warner = IntegratedDeviationWarner(model_path=link23_weights, threshold_m=threshold_m)

    if HAS_YOLO:
        print(f"[YOLO] モデルをロード中: {yolo_model_path} (推論解像度: {imgsz})")
        yolo_model = YOLO(yolo_model_path)
    else:
        print("[YOLO] ⚠️ ultralytics パッケージが見つかりません。")
        yolo_model = None

    is_cam = str(video_path).isdigit()
    cap = cv2.VideoCapture(int(video_path)) if is_cam else cv2.VideoCapture(video_path)

    if not cap.isOpened():
        print(f"⚠️ 動画ファイルまたはカメラを開けませんでした: {video_path}")
        return

    fps = cap.get(cv2.CAP_PROP_FPS) or 10.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    writer = None
    if save_output:
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

    frame_idx = 0
    d_native = 0.0

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        frame_idx += 1
        keypoints_17x3 = None
        bbox = None

        if yolo_model is not None:
            results = yolo_model(frame, imgsz=imgsz, conf=0.25, verbose=False)
            if len(results) > 0 and len(results[0].keypoints) > 0:
                kp_data = results[0].keypoints.data.cpu().numpy()
                boxes = results[0].boxes.xyxy.cpu().numpy()
                if len(kp_data) > 0:
                    keypoints_17x3 = kp_data[0]
                    bbox = boxes[0]

        if keypoints_17x3 is None:
            keypoints_17x3 = np.zeros((17, 3))
            keypoints_17x3[5] = [width * 0.45, height * 0.5, 0.9]
            keypoints_17x3[6] = [width * 0.55, height * 0.5, 0.9]

        imu_info = link1.estimate(keypoints_17x3)
        d_dot = max(0.0, imu_info["Ay"] * 0.2)
        d_native += d_dot * (1.0 / fps)

        warn_info = warner.update(d_native, d_dot, imu_info)
        annotated_frame = draw_hud(frame, keypoints_17x3, imu_info, warn_info, frame_idx, fps=fps, bbox=bbox)

        if writer is not None:
            writer.write(annotated_frame)

    cap.release()
    if writer is not None:
        writer.release()
    print(f"テスト完了。処理結果動画を保存しました: {output_path}")


if __name__ == "__main__":
    process_video_stream(
        video_path="input_video.mp4",
        output_path="output/annotated_test_output.mp4",
        yolo_model_path="yolo11m-pose.pt",
        threshold_m=0.3,
        imgsz=1280,
        show_gui=False,
    )
