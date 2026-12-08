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
        y = d[s + P - 1] - d[s + P:s + P + F]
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


def recording_id(npz_path):
    """Track files from the converter are named <recording>_veh<id>.npz."""
    stem = os.path.splitext(os.path.basename(npz_path))[0]
    recording, marker, _ = stem.rpartition("_veh")
    return recording if marker and recording else stem


def split_recordings(npz_files, cfg=CONFIG):
    val_ratio = cfg["val_ratio"]
    test_ratio = cfg["test_ratio"]
    if not (0 < val_ratio < 1 and 0 < test_ratio < 1
            and val_ratio + test_ratio < 1):
        raise ValueError("val_ratio and test_ratio must be positive and sum to less than 1")

    files_by_recording = {}
    for path in npz_files:
        files_by_recording.setdefault(recording_id(path), []).append(path)
    recording_ids = sorted(files_by_recording)

    rng = np.random.default_rng(cfg["seed"])
    max_recordings = cfg["max_recordings"]
    if max_recordings is not None:
        if max_recordings < 1:
            raise ValueError("max_recordings must be positive or None")
        rng.shuffle(recording_ids)
        recording_ids = recording_ids[:max_recordings]

    if len(recording_ids) < 3:
        raise ValueError(
            "学習・検証・テストに分割するには、少なくとも3つの録画が必要です")

    rng.shuffle(recording_ids)
    val_count = max(1, int(round(len(recording_ids) * val_ratio)))
    test_count = max(1, int(round(len(recording_ids) * test_ratio)))
    train_count = len(recording_ids) - val_count - test_count
    if train_count < 1:
        raise ValueError(
            "各データ分割に録画を割り当てられません。データ数または分割比率を確認してください")

    train_ids = recording_ids[:train_count]
    val_ids = recording_ids[train_count:train_count + val_count]
    test_ids = recording_ids[train_count + val_count:]
    return tuple(
        [path for recording in ids for path in files_by_recording[recording]]
        for ids in (train_ids, val_ids, test_ids)
    ), (train_ids, val_ids, test_ids)


def evaluate(model, loader, criterion, device, use_amp):
    model.eval()
    total_loss = 0.0
    total_samples = 0
    device_type = "cuda" if use_amp else "cpu"
    with torch.inference_mode():
        for bx, by in loader:
            bx = bx.to(device, non_blocking=use_amp)
            by = by.to(device, non_blocking=use_amp)
            with torch.amp.autocast(device_type, enabled=use_amp):
                loss = criterion(model(bx), by)
            total_loss += loss.item() * len(bx)
            total_samples += len(bx)
    return total_loss / total_samples


def train_model(npz_files, cfg=CONFIG):
    np.random.seed(cfg["seed"])
    torch.manual_seed(cfg["seed"])
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(cfg["seed"])

    file_splits, recording_splits = split_recordings(npz_files, cfg)
    datasets = [PoseDisplacementDataset(paths, cfg) for paths in file_splits]
    split_names = ("train", "validation", "test")
    for name, dataset in zip(split_names, datasets):
        if not len(dataset):
            raise ValueError(f"{name}データに学習可能なウィンドウがありません")

    workers = cfg["num_workers"]
    loader_options = {
        "batch_size": cfg["batch_size"],
        "num_workers": workers,
        "pin_memory": cfg["pin_memory"],
        "persistent_workers": cfg["persistent_workers"] and workers > 0,
    }
    generator = torch.Generator().manual_seed(cfg["seed"])
    train_loader = DataLoader(
        datasets[0], shuffle=True, generator=generator, **loader_options)
    val_loader = DataLoader(datasets[1], shuffle=False, **loader_options)
    test_loader = DataLoader(datasets[2], shuffle=False, **loader_options)

    print(
        f"録画数: train {len(recording_splits[0])} / "
        f"validation {len(recording_splits[1])} / "
        f"test {len(recording_splits[2])}")
    print(
        f"ウィンドウ数: train {len(datasets[0])} / "
        f"validation {len(datasets[1])} / test {len(datasets[2])}")

    device = cfg["device"]
    use_amp = cfg["amp"] and device.startswith("cuda")
    model = build_model(cfg).to(device)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    model_save_path = os.path.join(cfg["output_dir"], "best_model.pt")
    os.makedirs(cfg["output_dir"], exist_ok=True)

    best_val_loss = float("inf")
    best_epoch = 0
    epochs_without_improvement = 0
    for epoch in range(1, cfg["epochs"] + 1):
        model.train()
        train_loss_total = 0.0
        train_samples = 0
        for bx, by in train_loader:
            bx = bx.to(device, non_blocking=use_amp)
            by = by.to(device, non_blocking=use_amp)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda" if use_amp else "cpu", enabled=use_amp):
                loss = criterion(model(bx), by)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            train_loss_total += loss.item() * len(bx)
            train_samples += len(bx)

        train_loss = train_loss_total / train_samples
        val_loss = evaluate(model, val_loader, criterion, device, use_amp)
        print(
            f"Epoch {epoch:02d}/{cfg['epochs']} | "
            f"Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f}")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = epoch
            epochs_without_improvement = 0
            torch.save(model.state_dict(), model_save_path)
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= cfg["patience"]:
                print(f"Early stopping at epoch {epoch}")
                break

    model.load_state_dict(
        torch.load(model_save_path, map_location=device, weights_only=True))
    test_loss = evaluate(model, test_loader, criterion, device, use_amp)
    print(f"Best epoch: {best_epoch} | Test Loss: {test_loss:.4f}")
    print(f"学習完了。モデルを保存しました: {model_save_path}")
    return model_save_path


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
        train_model(npz_files)
