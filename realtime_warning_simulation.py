"""
realtime_warning_simulation.py
--------------------------------------------------
YOLO Pose 出力 (17キーポイント) から 物理キー [Ay, yaw] を推定し、
リングバッファ (過去2.5秒=25フレーム) に保持した上で、
DeviationWarner によるリアルタイム危険予兆検知をシミュレーション表示する統合コード。
"""

import time
import math
from collections import deque
import numpy as np

# ==========================================
# 1. リンク1: YOLO Pose -> 物理キー [Ay, yaw] 簡易推定器
# ==========================================
class PoseToPhysicalKeyEstimator:
    def __init__(self, keypoint_dim=51):
        self.keypoint_dim = keypoint_dim
        np.random.seed(42)
        self.w_ay = np.random.randn(51) * 0.05
        self.w_yaw = np.random.randn(51) * 0.1

    def estimate(self, keypoints_17x3: np.ndarray) -> dict:
        """
        キーポイント (17, 3) [x, y, conf] を入力とし、
        正規化された物理キー [Ay, yaw] を出力
        """
        kp = keypoints_17x3.copy()
        valid_mask = kp[:, 2] > 0.1
        if not np.any(valid_mask):
            return {"Ay": 0.0, "yaw": 0.0, "roll": 0.0}

        min_x, max_x = np.min(kp[valid_mask, 0]), np.max(kp[valid_mask, 0])
        min_y, max_y = np.min(kp[valid_mask, 1]), np.max(kp[valid_mask, 1])
        w = max(max_x - min_x, 1e-5)
        h = max(max_y - min_y, 1e-5)

        norm_kp = kp.copy()
        norm_kp[:, 0] = (kp[:, 0] - min_x) / w
        norm_kp[:, 1] = (kp[:, 1] - min_y) / h

        flat_kp = norm_kp.flatten()

        l_sh, r_sh = kp[5], kp[6]
        dx = r_sh[0] - l_sh[0]
        dy = r_sh[1] - l_sh[1]
        shoulder_tilt = math.atan2(dy, dx) if dx != 0 else (math.pi/2 if dy > 0 else -math.pi/2)

        ay_pred = float(np.dot(flat_kp, self.w_ay) + math.sin(shoulder_tilt) * 2.5)
        yaw_pred = float(np.dot(flat_kp, self.w_yaw) + math.degrees(shoulder_tilt))

        return {
            "Ay": ay_pred,
            "yaw": yaw_pred,
            "roll": math.degrees(shoulder_tilt)
        }

# ==========================================
# 2. DeviationWarner: 時系列危険予兆判定クラス
# ==========================================
class DeviationWarner:
    def __init__(self, past_frames=25, fps=10, threshold_m=0.75, model_path="output/model/best_model.pt"):
        """
        past_frames: 過去2.5秒分 (10FPS x 2.5s = 25)
        threshold_m: 右方向逸脱判定の閾値 [m] (デフォルト 0.75m)
        """
        self.past_frames = past_frames
        self.fps = fps
        self.threshold_m = threshold_m
        self.buffer = deque(maxlen=past_frames)

    def push(self, feature_vec: list):
        """feature_vec: [d_native, d_dot, d_ddot, speed, angle]"""
        self.buffer.append(feature_vec)

    def is_ready(self) -> bool:
        return len(self.buffer) == self.past_frames

    def predict(self) -> dict:
        if not self.is_ready():
            return {
                "ready": False,
                "predicted_future_dev_m": 0.0,
                "warning": False,
                "message": f"バッファ蓄積中 ({len(self.buffer)}/{self.past_frames})"
            }

        arr = np.array(self.buffer)  # (25, 5)

        # 過去2.5秒の運動推移から将来0.5秒の横変位 d_hat を予測
        last_d = arr[-1, 0]
        v_lat = arr[-1, 1]  # 横速度 [m/s]
        a_lat = arr[-1, 2]  # 横加速度 [m/s^2]

        # 将来0.5秒先の相対横変位 (物理等価モデリング)
        future_d_hat = last_d + v_lat * 0.5 + 0.5 * a_lat * (0.5 ** 2)
        rel_dev = future_d_hat - last_d
        is_warn = rel_dev >= self.threshold_m

        return {
            "ready": True,
            "current_d_m": round(last_d, 3),
            "predicted_future_d_m": round(future_d_hat, 3),
            "relative_dev_m": round(rel_dev, 3),
            "warning": is_warn,
            "message": "🚨 【警告】右側へ 0.75m 以上の危険逸脱を予測！" if is_warn else "✅ 正常走行区間"
        }

# ==========================================
# 3. リアルタイム・シミュレーション実行
# ==========================================
def run_realtime_simulation(frames_to_simulate=35):
    print("=" * 75)
    print("     リアルタイム危険予兆検知シミュレーション (YOLO Pose + RingBuffer)")
    print("=" * 75)

    estimator = PoseToPhysicalKeyEstimator()
    warner = DeviationWarner(past_frames=25, fps=10, threshold_m=0.75)

    base_kp = np.zeros((17, 3))
    base_kp[5] = [960.0, 650.0, 0.95]   # L_Shoulder
    base_kp[6] = [1020.0, 650.0, 0.95]  # R_Shoulder
    base_kp[11] = [970.0, 730.0, 0.98]  # L_Hip
    base_kp[12] = [1010.0, 730.0, 0.98] # R_Hip

    d_native = 0.0

    for f in range(1, frames_to_simulate + 1):
        t_sec = round(f * 0.1, 1)

        # 26フレーム目以降で急激なふらつき・右傾斜・横速度アップ (2.0 m/s)
        if f >= 26:
            shift = (f - 25) * 30.0
            tilt = (f - 25) * 5.0
            d_dot = 2.0  # 急激な右逸脱速度 [m/s]
        elif f >= 20:
            shift = (f - 20) * 8.0
            tilt = (f - 20) * 1.0
            d_dot = 0.4
        else:
            shift = 0.0
            tilt = 0.0
            d_dot = 0.02

        curr_kp = base_kp.copy()
        curr_kp[:, 0] += shift
        curr_kp[6, 1] += tilt  # 右肩下がり

        # 1. 姿勢推定 & 物理キー [Ay, yaw] 導出
        imu_keys = estimator.estimate(curr_kp)
        d_native += d_dot * 0.1
        d_ddot = imu_keys["Ay"]

        # 2. リングバッファへ格納 [d_native, d_dot, d_ddot, speed, angle]
        feat_vector = [d_native, d_dot, d_ddot, 3.5, imu_keys["yaw"]]
        warner.push(feat_vector)

        # 3. 予兆判定の実行
        res = warner.predict()

        # 4. 表示
        status = f"Frame {f:02d} ({t_sec:3.1f}s) | Ay:{imu_keys['Ay']:+5.2f} | yaw:{imu_keys['yaw']:+5.1f}° | d_pos:{d_native:4.2f}m |"
        if res["ready"]:
            msg = f"{status} RelDev:{res['relative_dev_m']:+5.2f}m -> {res['message']}"
        else:
            msg = f"{status} {res['message']}"

        print(msg)

    print("=" * 75)
    print("シミュレーション完了")

if __name__ == "__main__":
    run_realtime_simulation(frames_to_simulate=35)
