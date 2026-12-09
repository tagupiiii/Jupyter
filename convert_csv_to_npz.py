"""
BikeZ-ETH 自然観測データ (Zenodo 22089103) のCSVから
学習用 npz サンプルを生成する変換スクリプト
- 入力: data/bikez_eth/location_*/ 以下の *_lane.csv (10fps, 31カラム)
- 出力: output/dataset_traj/*.npz (1ファイル = 1トラック)
- 右1m以上の変位イベントを含むトラックを優先的に保存
"""

import os
import glob
import sys
import numpy as np
import pandas as pd

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

CONFIG = {
    "traj_globs": (
        "data/bikez_eth/location/*.csv",
        "data/bikez_eth/location_*/*.csv",
        "data/bikez_eth/location_*/*lane.csv",
    ),
    "output_dir": "output/dataset_traj",
    "fps": 10,                    # このデータセットは10fps
    "disp_threshold": 1.0,        # 右1m以上の変位
    "min_track_frames": 50,       # 5秒未満のトラックは除外
    "event_margin_frames": 15,    # イベント前後1.5秒のコンテキスト
}


def detect_right_deviation_events(d_native, d_dot, cfg):
    """
    右方向(d_nativeが減少=負方向)への変位が threshold 以上の区間を検出。
    戻り値: [(start, end), ...]
    """
    d_native = np.asarray(d_native, dtype=np.float64)
    n = len(d_native)
    threshold = float(cfg["disp_threshold"])
    margin = int(cfg["event_margin_frames"])
    events = []
    i = 0

    while i < n:
        if not np.isfinite(d_native[i]):
            i += 1
            continue

        peak_idx = i
        peak_val = d_native[i]
        j = i + 1
        crossing_end = None

        while j < n:
            value = d_native[j]
            if not np.isfinite(value):
                j += 1
                continue

            if value > peak_val:
                peak_idx = j
                peak_val = value
            elif peak_val - value >= threshold:
                crossing_end = j
                break
            j += 1

        if crossing_end is None:
            i = peak_idx + 1
            continue

        s = max(0, peak_idx - margin)
        e = min(n, crossing_end + margin)

        if events and s <= events[-1][1]:
            events[-1] = (events[-1][0], max(events[-1][1], e))
        else:
            events.append((s, e))
        i = crossing_end + 1

    return events


def max_rightward_deviation(d_native):
    """Return the largest peak-to-later-trough drop in d_native."""
    if len(d_native) < 2:
        return 0.0

    peak = float(d_native[0])
    max_deviation = 0.0
    for value in d_native[1:]:
        value = float(value)
        max_deviation = max(max_deviation, peak - value)
        peak = max(peak, value)
    return max_deviation


def convert_csv_to_npz(cfg=CONFIG):
    os.makedirs(cfg["output_dir"], exist_ok=True)
    patterns = cfg.get("traj_globs")
    if patterns is None:
        patterns = (cfg["traj_glob"],)
    csv_files = sorted({
        csv_path
        for pattern in patterns
        for csv_path in glob.glob(pattern)
    })
    if not csv_files:
        raise FileNotFoundError(
            "CSVが見つかりません: "
            + ", ".join(patterns)
        )

    summary = []
    n_samples = 0
    for csv_path in csv_files:
        rec_name = os.path.splitext(os.path.basename(csv_path))[0]
        required = {"veh_id", "time", "d_native", "d_dot", "d_ddot",
                    "in_bike_lane", "speed_ekf", "angle_ekf"}
        df = pd.read_csv(csv_path, usecols=lambda column: column in required)
        missing = required - set(df.columns)
        if missing:
            print(f"[skip] {rec_name}: カラム不足 {missing}")
            continue

        numeric_columns = [
            "time", "d_native", "d_dot", "d_ddot",
            "speed_ekf", "angle_ekf", "in_bike_lane",
        ]
        df[numeric_columns] = df[numeric_columns].apply(
            pd.to_numeric, errors="coerce")
        df = df.dropna(subset=["veh_id", "d_native"])

        for veh_id, track in df.groupby("veh_id"):
            track = track.sort_values("time")
            if len(track) < cfg["min_track_frames"]:
                continue

            d_native = track["d_native"].to_numpy(np.float64)
            d_native = np.nan_to_num(d_native, nan=0.0, posinf=0.0, neginf=0.0)
            d = d_native.astype(np.float32)
            events = detect_right_deviation_events(
                d, track["d_dot"].to_numpy(np.float32), cfg)
            if not events:
                continue   # 右1m変位イベントを含まないトラックは保存しない

            # トラック全体を1サンプルとして保存 (学習時に窓切り出し)
            try:
                numeric_id = float(veh_id)
                veh_label = int(numeric_id) if numeric_id.is_integer() else str(veh_id)
            except (TypeError, ValueError):
                veh_label = str(veh_id)
            out_name = f"{rec_name}_veh{veh_label}.npz"
            np.savez_compressed(
                os.path.join(cfg["output_dir"], out_name),
                time=track["time"].to_numpy(np.float32),
                d_native=d,
                d_dot=track["d_dot"].fillna(0).to_numpy(np.float32),
                d_ddot=track["d_ddot"].fillna(0).to_numpy(np.float32),
                speed=track["speed_ekf"].fillna(0).to_numpy(np.float32),
                angle=track["angle_ekf"].fillna(0).to_numpy(np.float32),
                in_bike_lane=track["in_bike_lane"].fillna(0).to_numpy(np.int8),
                events=np.array(events, dtype=np.int32),  # イベント区間
            )
            n_samples += 1
            max_dev = max(
                max_rightward_deviation(d[s:e])
                for s, e in events
            )
            summary.append({
                "file": out_name, "recording": rec_name,
                "veh_id": veh_label, "n_frames": len(track),
                "n_events": len(events),
                "max_right_dev_m": max_dev,
            })

    pd.DataFrame(summary).to_csv(
        os.path.join(cfg["output_dir"], "samples_summary.csv"), index=False)
    print(f"生成サンプル数: {n_samples} トラック "
          f"(右{cfg['disp_threshold']}m以上の変位イベントを含む)")
    print(f"保存先: {cfg['output_dir']}")


if __name__ == "__main__":
    convert_csv_to_npz()
