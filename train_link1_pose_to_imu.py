"""
train_link1_pose_to_imu.py

リンク1: YOLO Pose の骨格特徴量 (51次元) から 物理IMU値 [roll, yaw_sin, yaw_cos, Ax, Ay, Az] への
瞬時マッピングモデル (MLP: PoseToIMUMapper) の学習スクリプト。
- YOLO11m-pose 出力との親和性を向上
- データリーク防止のため Adq_x セッション単位で分割評価
- 保存先: output/link1/link1_pose_to_imu.pt
"""

import os
import re
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

CONFIG = {
    "cache_path": "output/link1/keypoints_cache.npz",
    "output_dir": "output/link1",
    "in_dim": 51,
    "out_dim": 6,  # [roll, yaw_sin, yaw_cos, Ax, Ay, Az]
    "hidden_dims": [128, 64],
    "dropout": 0.2,
    "lr": 1e-3,
    "batch_size": 32,
    "epochs": 30,
    "seed": 42,
    "device": "cuda" if torch.cuda.is_available() else "cpu",
}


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


class Link1Dataset(Dataset):
    def __init__(self, X: np.ndarray, Y: np.ndarray):
        self.X = torch.from_numpy(X.astype(np.float32))
        self.Y = torch.from_numpy(Y.astype(np.float32))

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.Y[idx]


def normalize_title(value):
    title = os.path.splitext(os.path.basename(str(value).strip()))[0]
    return re.sub(r"\s+", "", title).casefold()


def normalize_column(value):
    return re.sub(r"[^a-z0-9]", "", str(value).casefold())


def load_session_targets(session_name):
    xlsx_path = os.path.join(
        "data", "Image_Crops", session_name, f"{session_name}.xlsx")
    if not os.path.isfile(xlsx_path):
        raise FileNotFoundError(f"IMU Excelファイルが見つかりません: {xlsx_path}")

    df = pd.read_excel(xlsx_path, engine="openpyxl")
    columns = {}
    for column in df.columns:
        normalized = normalize_column(column)
        columns.setdefault(normalized, []).append(column)

    aliases = {
        "yaw": ("yawb", "yawbcorr"),
        "roll": ("rollb", "rollbcorr"),
        "ax": ("axb",),
        "ay": ("ayb",),
        "az": ("azb",),
    }
    if "dato" not in columns:
        raise ValueError(f"{xlsx_path}: 'dato' タイトル列がありません")
    if len(columns["dato"]) != 1:
        raise ValueError(f"{xlsx_path}: 'dato' 列名が重複しています")

    selected = {}
    for target, candidates in aliases.items():
        match = next((name for name in candidates if name in columns), None)
        if match is None:
            raise ValueError(
                f"{xlsx_path}: IMU列がありません。候補: {', '.join(candidates)}")
        if len(columns[match]) != 1:
            raise ValueError(f"{xlsx_path}: IMU列名が重複しています: {match}")
        selected[target] = columns[match][0]

    raw = df[
        [columns["dato"][0], selected["yaw"], selected["roll"],
         selected["ax"], selected["ay"], selected["az"]]
    ].copy()
    raw.columns = ["title", "yaw", "roll", "ax", "ay", "az"]
    for column in ("yaw", "roll", "ax", "ay", "az"):
        raw[column] = pd.to_numeric(raw[column], errors="coerce")

    targets_by_title = {}
    for row in raw.itertuples(index=False):
        title_key = normalize_title(row.title)
        if not title_key:
            continue
        if title_key in targets_by_title:
            raise ValueError(
                f"{xlsx_path}: 重複するdatoタイトルがあります: {row.title}")
        yaw_rad = np.deg2rad(row.yaw)
        targets_by_title[title_key] = np.asarray(
            [row.roll, np.sin(yaw_rad), np.cos(yaw_rad),
             row.ax, row.ay, row.az],
            dtype=np.float32,
        )
    return targets_by_title


def train_link1():
    print("=" * 75)
    print("      [Link 1] Pose -> IMU 瞬時マッピングモデル学習 (YOLO11m-pose対応)")
    print("=" * 75)

    os.makedirs(CONFIG["output_dir"], exist_ok=True)
    model_save_path = os.path.join(CONFIG["output_dir"], "link1_pose_to_imu.pt")

    if not os.path.exists(CONFIG["cache_path"]):
        raise FileNotFoundError(
            f"キーポイントキャッシュが見つかりません: {CONFIG['cache_path']}")

    data = np.load(CONFIG["cache_path"])
    required_keys = {"features", "filenames", "detected"}
    missing_keys = required_keys - set(data.files)
    if missing_keys:
        raise ValueError(
            f"キャッシュに必要な項目がありません: {', '.join(sorted(missing_keys))}。"
            "run_yolo_pose.pyを再実行してください。")

    features = data["features"].astype(np.float32)
    filenames = data["filenames"]
    detected_mask = data["detected"].astype(bool)
    if not (len(features) == len(filenames) == len(detected_mask)):
        raise ValueError("features、filenames、detectedの件数が一致しません")

    target_cache = {}
    matched_features = []
    matched_targets = []
    matched_sessions = []
    no_detection_count = 0
    invalid_target_count = 0
    invalid_target_filenames = []
    for feature, filename, detected in zip(
            features, filenames, detected_mask):
        relative_path = str(filename).replace("\\", "/").lstrip("./")
        path_parts = relative_path.split("/")
        if len(path_parts) < 3 or path_parts[1].casefold() != "rgb_image":
            raise ValueError(
                f"画像タイトルからセッションを特定できません: {filename}")
        session_name = path_parts[0]
        if session_name not in target_cache:
            target_cache[session_name] = load_session_targets(session_name)

        title_key = normalize_title(path_parts[-1])
        target = target_cache[session_name].get(title_key)
        if target is None:
            raise ValueError(
                f"{filename}: Excelのdato列に一致するタイトルがありません")
        if not detected:
            no_detection_count += 1
            continue
        if not np.all(np.isfinite(target)):
            invalid_target_count += 1
            invalid_target_filenames.append(str(filename))
            continue

        matched_features.append(feature)
        matched_targets.append(target)
        matched_sessions.append(session_name)

    if not matched_features:
        raise ValueError("有効な画像・IMUラベルの組み合わせがありません")

    X = np.asarray(matched_features, dtype=np.float32)
    Y = np.asarray(matched_targets, dtype=np.float32)
    sessions = np.asarray(matched_sessions)
    unique_sessions = np.unique(sessions)
    if len(unique_sessions) < 2:
        raise ValueError(
            "セッション単位で学習・検証を分割するには2セッション以上必要です")

    rng = np.random.default_rng(CONFIG["seed"])
    shuffled_sessions = unique_sessions.copy()
    rng.shuffle(shuffled_sessions)
    val_session_count = max(1, int(round(len(shuffled_sessions) * 0.2)))
    val_session_count = min(val_session_count, len(shuffled_sessions) - 1)
    val_sessions = set(shuffled_sessions[:val_session_count])
    val_indices = np.flatnonzero(np.isin(sessions, list(val_sessions)))
    train_indices = np.flatnonzero(~np.isin(sessions, list(val_sessions)))

    print(f"タイトル一致・検出成功: {len(X)} 件")
    print(f"検出失敗のため除外: {no_detection_count} 件")
    print(f"IMU値不正のため除外: {invalid_target_count} 件")
    for filename in invalid_target_filenames:
        print(f"  IMU値不正: {filename}")
    print(
        f"セッション分割: train {len(train_indices)} 件 / "
        f"validation {len(val_indices)} 件")

    train_ds = Link1Dataset(X[train_indices], Y[train_indices])
    val_ds = Link1Dataset(X[val_indices], Y[val_indices])

    train_loader = DataLoader(train_ds, batch_size=CONFIG["batch_size"], shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=CONFIG["batch_size"], shuffle=False)

    model = PoseToIMUMapper(
        in_dim=CONFIG["in_dim"],
        out_dim=CONFIG["out_dim"],
        hidden_dims=CONFIG["hidden_dims"],
        dropout=CONFIG["dropout"],
    ).to(CONFIG["device"])

    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=CONFIG["lr"])

    best_val_loss = float("inf")

    for epoch in range(1, CONFIG["epochs"] + 1):
        model.train()
        train_loss = 0.0
        for bx, by in train_loader:
            bx, by = bx.to(CONFIG["device"]), by.to(CONFIG["device"])
            optimizer.zero_grad()
            out = model(bx)
            loss = criterion(out, by)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * len(bx)
        train_loss /= len(train_ds)

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for bx, by in val_loader:
                bx, by = bx.to(CONFIG["device"]), by.to(CONFIG["device"])
                out = model(bx)
                loss = criterion(out, by)
                val_loss += loss.item() * len(bx)
        val_loss /= len(val_ds)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), model_save_path)

        if epoch % 5 == 0 or epoch == CONFIG["epochs"]:
            print(f"Epoch {epoch:02d}/{CONFIG['epochs']} | Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f}")

    print(f"学習完了。モデルを保存しました: {model_save_path}")


if __name__ == "__main__":
    train_link1()
