"""
run_yolo_pose.py

YOLO11m-pose を用いて画像・動画からサイクリストの17キーポイント (x, y, conf) を高精度抽出し、
BBox相対正規化特徴量 (51次元) として保存するデータ準備スクリプト。
- デフォルトモデル: yolo11m-pose.pt
- デフォルト推論解像度: 1280 (CPU環境でのメモリ使用量を抑制)
"""

import os
import glob
import numpy as np
import cv2
import torch

try:
    from ultralytics import YOLO
    HAS_YOLO = True
except ImportError:
    HAS_YOLO = False


def normalize_keypoints(kp_17x3: np.ndarray, conf_threshold: float = 0.25) -> np.ndarray:
    """
    17キーポイント (17, 3) [x, y, conf] を BBox 基準相対座標 (-0.5 〜 +0.5) に正規化し
    51次元ベクトル (x1, y1, c1, x2, y2, c2, ...) を返す。
    """
    xy = kp_17x3[:, :2]
    conf = kp_17x3[:, 2:]
    valid_mask = (conf > conf_threshold).flatten()

    if not np.any(valid_mask):
        return np.zeros((51,), dtype=np.float32)

    valid_xy = xy[valid_mask]
    xmin, ymin = np.min(valid_xy, axis=0)
    xmax, ymax = np.max(valid_xy, axis=0)

    w = max(xmax - xmin, 1e-6)
    h = max(ymax - ymin, 1e-6)

    norm_x = (xy[:, 0] - xmin) / w - 0.5
    norm_y = (xy[:, 1] - ymin) / h - 0.5

    norm_kp = np.stack([norm_x, norm_y, conf.flatten()], axis=1)
    return norm_kp.flatten().astype(np.float32)


def process_video_or_images(
    source_dir: str,
    output_cache_path: str = "output/link1/keypoints_cache.npz",
    model_path: str = "yolo11m-pose.pt",
    imgsz: int = 1280,
    conf_threshold: float = 0.25,
):
    if not HAS_YOLO:
        print("[YOLO Pose] ⚠️ ultralytics パッケージが見つかりません。")
        return

    if not os.path.isdir(source_dir):
        raise FileNotFoundError(f"画像フォルダが見つかりません: {source_dir}")

    image_paths = sorted(
        path for path in glob.glob(
            os.path.join(source_dir, "**", "*"), recursive=True)
        if os.path.isfile(path)
        and os.path.splitext(path)[1].lower() in {
            ".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    )
    rgb_image_paths = [
        path for path in image_paths
        if os.path.basename(os.path.dirname(path)).lower() == "rgb_image"
    ]
    if rgb_image_paths:
        image_paths = rgb_image_paths
    if not image_paths:
        raise FileNotFoundError(f"画像ファイルが見つかりません: {source_dir}")

    extracted_features = []
    metadata = []
    detected_mask = []
    detection_count = 0

    print(f"[YOLO Pose] 処理対象画像数: {len(image_paths)}")
    print(f"[YOLO Pose] モデルロード中: {model_path} (推論解像度: {imgsz})")
    if not torch.cuda.is_available():
        torch.set_num_threads(1)
    model = YOLO(model_path)
    output_dir = os.path.dirname(output_cache_path)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)

    for img_path in image_paths:
        results = model(img_path, imgsz=imgsz, conf=conf_threshold, verbose=False)
        feat_51 = np.zeros((51,), dtype=np.float32)
        detected = False
        if len(results) > 0 and len(results[0].keypoints) > 0:
            kp_data = results[0].keypoints.data.cpu().numpy()
            if len(kp_data) > 0:
                kp_17x3 = kp_data[0]
                feat_51 = normalize_keypoints(kp_17x3, conf_threshold=conf_threshold)
                detected = True
                detection_count += 1

        extracted_features.append(feat_51)
        metadata.append(
            os.path.relpath(img_path, source_dir).replace(os.sep, "/"))
        detected_mask.append(detected)

    if extracted_features:
        feats_arr = np.array(extracted_features, dtype=np.float32)
        np.savez_compressed(
            output_cache_path,
            features=feats_arr,
            filenames=metadata,
            detected=np.asarray(detected_mask, dtype=np.bool_),
        )
        print(f"[YOLO Pose] 検出成功: {detection_count}/{len(image_paths)} 画像")
        print(f"[YOLO Pose] 抽出完了: {len(feats_arr)} 画像分を {output_cache_path} に保存しました。")
    else:
        print(f"[YOLO Pose] ⚠️ 対象画像がありませんでした "
              f"(画像数: {len(image_paths)}).")


if __name__ == "__main__":
    process_video_or_images(
        source_dir="data/Image_Crops",
        output_cache_path="output/link1/keypoints_cache.npz",
        model_path="yolo11m-pose.pt",
        imgsz=1280,
        conf_threshold=0.25,
    )
