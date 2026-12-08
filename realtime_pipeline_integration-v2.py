"""
realtime_pipeline_integration-v2.py

YOLO11m-pose -> Link1 (PoseToIMUMapper) -> RingBuffer -> Link2+3 (TransformerPredictor)
統合リアルタイム危険予兆検知パイプライン
- 危険予兆閾値: 0.3m (右方向へ 0.3m 以上の逸脱を予測した場合にアラート発報)
- センサ感度ゲイン補正対応
"""

import os
import math
from collections import deque
import numpy as np
import torch
import torch.nn as nn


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
            print(f"[Link1] 重みファイルを読み込みました: {model_path}")
        else:
            print(f"[Link1] ⚠️ 重みファイルが見つかりません ({model_path})。初期化重みで動作します。")
        self.model.eval()

    def estimate(self, keypoints_17x3: np.ndarray) -> dict:
        norm_feat = normalize_kp(keypoints_17x3)
        x_tensor = torch.from_numpy(norm_feat[None, :]).to(self.device)

        with torch.no_grad():
            out = self.model(x_tensor).cpu().numpy()[0]

        # 幾何学的傾き (両肩) の動的ゲイン補正
        l_sh, r_sh = keypoints_17x3[5], keypoints_17x3[6]
        dx = r_sh[0] - l_sh[0]
        dy = r_sh[1] - l_sh[1]
        shoulder_tilt = math.atan2(dy, dx) if dx != 0 else 0.0

        roll_pred = float(out[0]) * self.gain
        yaw_sin, yaw_cos = float(out[1]), float(out[2])
        yaw_deg = float(np.rad2deg(np.arctan2(yaw_sin, yaw_cos)) % 360.0)
        ax_pred = float(out[3])
        ay_pred = float(out[4]) * self.gain + math.sin(shoulder_tilt) * 2.0  # 傾き連動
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
            print(f"[Link2+3] 重みファイルを読み込みました: {model_path}")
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
            future_pred = self.model(x_tensor).cpu().numpy()[0]  # (5,)

        rel_dev_max = float(future_pred.max())
        is_warn = rel_dev_max >= self.threshold_m

        return {
            "ready": True,
            "current_d_m": round(d_native, 3),
            "predicted_dev_m": round(rel_dev_max, 3),
            "warn": is_warn,
            "message": f"🚨 【警告】右側へ {self.threshold_m}m 以上の危険逸脱を予測！" if is_warn else "✅ 正常走行区間"
        }


def run_pipeline_test():
    print("=" * 75)
    print("      統合パイプライン動作確認 (YOLO11m-pose + 0.3m閾値)")
    print("=" * 75)
    link1 = Link1IMUEstimator()
    warner = IntegratedDeviationWarner(threshold_m=0.3)

    dummy_kp = np.zeros((17, 3), dtype=np.float32)
    dummy_kp[5] = [600, 300, 0.9]
    dummy_kp[6] = [680, 300, 0.9]

    imu_info = link1.estimate(dummy_kp)
    warn_info = warner.update(0.1, 0.05, imu_info)
    print(f"IMU Estimate: {imu_info}")
    print(f"Warner Output: {warn_info}")


if __name__ == "__main__":
    run_pipeline_test()
