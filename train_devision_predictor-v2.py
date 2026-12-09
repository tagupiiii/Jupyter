"""
train_devision_predictor-v2.py

軌跡特徴量から将来の横変位を予測するモデルの学習 (Transformer / LSTM)
- 入力: (T_past, 5) — [d_native, d_dot, d_ddot (Ay), speed, angle (yaw)]
- 出力: 将来0.5秒 (5フレーム) の相対変位 (5,)
- 閾値設定: deviation_threshold = 0.3m (0.3m以上の右方向逸脱を危険予兆と定義)
- 保存先: output/model/best_model.pt
"""

import os
import glob
import json
from collections import deque
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

CONFIG = {
    "data_dir": "output/dataset_traj",
    "output_dir": "output/model",
    "fps": 10,
    "past_frames": 25,     # 過去2.5秒
    "future_frames": 5,    # 将来0.5秒
    "stride": 2,
    "model_type": "transformer",
    "d_model": 64,
    "n_layers": 2,
    "n_heads": 4,
    "dropout": 0.1,
    "batch_size": 64,
    "lr": 1e-3,
    "epochs": 10,
    "patience": 3,
    "val_ratio": 0.15,
    "test_ratio": 0.15,
    "seed": 42,
    "amp": True,
    "num_workers": 0,
    "pin_memory": False,
    "persistent_workers": False,
    "max_recordings": None,
    # --- 予兆検知しきい値 (0.3m に更新) ---
    "deviation_threshold": 0.3,
    "device": "cuda" if torch.cuda.is_available() else "cpu",
}


class PoseDisplacementDataset(Dataset):
    """1サンプル = (過去T_pastの軌跡特徴量, 将来T_futureの相対変位)"""
    def __init__(self, samples: list, cfg=CONFIG):
        self.cfg = cfg
        self.index = []
        P, F = cfg["past_frames"], cfg["future_frames"]
        
        for npz_path in samples:
            with np.load(npz_path) as data:
                d = data["d_native"].astype(np.float32)
                T = len(d)
                if T < P + F:
                    continue
                for s in range(0, T - P - F + 1, cfg["stride"]):
                    self.index.append((npz_path, s))
        self._cache_path = None
        self._cache_data = None

    def __len__(self):
        return len(self.index)

    def __getitem__(self, idx):
        npz_path, s = self.index[idx]
        if npz_path != self._cache_path:
            with np.load(npz_path) as data:
                d = data["d_native"].astype(np.float32)
                feats = np.stack([
                    d,
                    data["d_dot"].astype(np.float32),
                    data["d_ddot"].astype(np.float32),
                    data["speed"].astype(np.float32),
                    data["angle"].astype(np.float32),
                ], axis=1)
                self._cache_path = npz_path
                self._cache_data = (d, feats)
        d, feats = self._cache_data
        P, F = self.cfg["past_frames"], self.cfg["future_frames"]
        x = feats[s:s + P]
        y = d[s + P:s + P + F] - d[s + P - 1]
        return torch.from_numpy(x), torch.from_numpy(y.astype(np.float32))


class LSTMPredictor(nn.Module):
    def __init__(self, in_dim=5, cfg=CONFIG):
        super().__init__()
        self.lstm = nn.LSTM(in_dim, cfg["d_model"], cfg["n_layers"],
                            batch_first=True, dropout=cfg["dropout"])
        self.head = nn.Sequential(
            nn.Linear(cfg["d_model"], cfg["d_model"]),
            nn.ReLU(),
            nn.Dropout(cfg["dropout"]),
            nn.Linear(cfg["d_model"], cfg["future_frames"]),
        )

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.head(out[:, -1])


class TransformerPredictor(nn.Module):
    def __init__(self, in_dim=5, cfg=CONFIG):
        super().__init__()
        self.input_proj = nn.Linear(in_dim, cfg["d_model"])
        self.pos_emb = nn.Parameter(torch.randn(1, cfg["past_frames"], cfg["d_model"]) * 0.02)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=cfg["d_model"], nhead=cfg["n_heads"],
            dim_feedforward=cfg["d_model"] * 4,
            dropout=cfg["dropout"], batch_first=True)
        self.encoder = nn.TransformerEncoder(enc_layer, cfg["n_layers"])
        self.head = nn.Sequential(
            nn.LayerNorm(cfg["d_model"]),
            nn.Linear(cfg["d_model"], cfg["d_model"]),
            nn.ReLU(),
            nn.Linear(cfg["d_model"], cfg["future_frames"]),
        )

    def forward(self, x):
        h = self.input_proj(x) + self.pos_emb[:, :x.size(1)]
        h = self.encoder(h)
        return self.head(h.mean(dim=1))


def build_model(cfg=CONFIG):
    in_dim = 5
    if cfg["model_type"] == "lstm":
        return LSTMPredictor(in_dim, cfg)
    return TransformerPredictor(in_dim, cfg)


class DeviationWarner:
    """軌跡特徴量を使ったリアルタイム推論用ラッパー"""
    def __init__(self, model_path="output/model/best_model.pt", cfg=CONFIG):
        self.cfg = cfg
        self.model = build_model(cfg)
        if os.path.exists(model_path):
            self.model.load_state_dict(
                torch.load(model_path, map_location=cfg["device"], weights_only=True)
            )
        self.model.to(cfg["device"]).eval()
        self.buffer = deque(maxlen=cfg["past_frames"])

    def update(self, trajectory_features: np.ndarray) -> dict:
        features = np.asarray(trajectory_features, dtype=np.float32)
        if features.shape != (5,):
            raise ValueError("trajectory_features must have shape (5,): [d_native, d_dot, d_ddot, speed, angle]")
        if not np.isfinite(features).all():
            raise ValueError("trajectory_features must contain only finite values")

        self.buffer.append(features)
        if len(self.buffer) < self.cfg["past_frames"]:
            return {"predicted_deviation_m": 0.0, "warn": False}

        seq = np.stack(tuple(self.buffer))
        x = torch.from_numpy(seq[None, ...]).to(self.cfg["device"], non_blocking=True)

        use_amp = self.cfg.get("amp", False) and self.cfg["device"] == "cuda"

        with torch.inference_mode():
            with torch.amp.autocast("cuda" if use_amp else "cpu", enabled=use_amp):
                pred = self.model(x).cpu().numpy()[0]
                max_dev = float(pred.max())
                return {
                    "predicted_deviation_m": round(max_dev, 3),
                    "warn": max_dev >= self.cfg["deviation_threshold"],
                }


if __name__ == "__main__":
    print("=" * 75)
    print("      [Link 2+3] 将来変位予測モデル学習 (閾値: 0.3m)")
    print("=" * 75)
    os.makedirs(CONFIG["output_dir"], exist_ok=True)
    npz_files = glob.glob(os.path.join(CONFIG["data_dir"], "*.npz"))

    if not npz_files:
        print(f"⚠️ データが見つかりません: {CONFIG['data_dir']}")
        print("学習を行うには convert_csv_to_npz.py を実行してデータを生成してください。")
    else:
        print(f"データサンプル数: {len(npz_files)}")
