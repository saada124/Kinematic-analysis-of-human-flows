"""
Script extract_dataset.py
Extrait des séquences de 30 frames (72 caractéristiques/frame : 66 pose normalisée + 6 cinématiques)
à partir de vidéos réelles classées dans :
  data/raw_videos/Immobile/
  data/raw_videos/Marche/
  data/raw_videos/Course/
  data/raw_videos/Chute/

- Sépare les jeux train/val PAR VIDÉO (évite toute fuite de données entre fenêtres glissantes)
- Applique des augmentations sur le train (miroir horizontal, bruit gaussien)
- Sauvegarde dans data/processed/dataset.npz
"""

import os
os.environ.setdefault("GLOG_minloglevel", "3")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("ABSL_MIN_LOG_LEVEL", "3")

import glob
from concurrent.futures import ProcessPoolExecutor, as_completed
from typing import List, Tuple
import cv2
import numpy as np

from src.pose_detector import PoseDetector
from src.dataset import extract_frame_features, TOTAL_FEATURE_DIM
from src.model import CLASSES, CLASS_TO_IDX


VIDEO_EXTENSIONS = ("*.mp4", "*.avi", "*.mov", "*.mkv", "*.webm", "*.ogv")


def extract_windows_from_video(
    video_path: str,
    detector: PoseDetector,
    seq_len: int = 30,
    stride: int = 5,
    max_frames: int = 300
) -> List[np.ndarray]:
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"[AVERTISSEMENT] Impossible d'ouvrir la vidéo : {video_path}")
        return []

    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps < 5.0 or fps > 120.0:
        fps = 25.0

    frame_feats: List[np.ndarray] = []
    prev_mid_hip = None
    frame_idx = 0

    while frame_idx < max_frames:
        ret, frame = cap.read()
        if not ret:
            break
        timestamp_ms = int(round((frame_idx / fps) * 1000.0))
        poses = detector.detect(frame, timestamp_ms=timestamp_ms)
        if poses:
            # On prend la personne principale (plus grande / première détectée)
            feat, prev_mid_hip = extract_frame_features(
                poses[0], frame.shape, prev_mid_hip=prev_mid_hip, fps=fps
            )
            frame_feats.append(feat)
        else:
            prev_mid_hip = None
        frame_idx += 1

    cap.release()

    windows: List[np.ndarray] = []
    if len(frame_feats) < seq_len:
        return windows

    arr = np.stack(frame_feats, axis=0)  # (T, 72)
    for start in range(0, len(arr) - seq_len + 1, stride):
        windows.append(arr[start:start + seq_len])
    return windows


def augment_window(window: np.ndarray, rng: np.random.Generator) -> List[np.ndarray]:
    """
    Génère des versions augmentées d'une fenêtre (30, 72) :
      1. Miroir horizontal (inversion X des 33 repères + inversion vx_norm)
      2. Miroir + léger bruit gaussien
    """
    augmented = []

    flipped = window.copy()
    # Coordonnées X aux indices pairs 0, 2, ..., 64
    flipped[:, 0:66:2] *= -1.0
    # Inversion de vx_norm (indice 66)
    flipped[:, 66] *= -1.0
    augmented.append(flipped)

    noisy = window.copy()
    noisy[:, :66] += rng.normal(0, 0.015, size=noisy[:, :66].shape).astype(np.float32)
    augmented.append(noisy)

    return augmented


def _process_video_worker(args: Tuple[str, int, int, int]) -> Tuple[str, List[np.ndarray]]:
    vpath, seq_len, stride, max_frames = args
    # Redirect OS-level stderr (fd 2) so LiteRT/MediaPipe C++ INFO/WARNING logs don't spam the console
    devnull_fd = os.open(os.devnull, os.O_WRONLY)
    saved_stderr_fd = os.dup(2)
    os.dup2(devnull_fd, 2)
    os.close(devnull_fd)
    try:
        detector = PoseDetector(
            model_path="models/pose_landmarker_full.task",
            num_poses=1,
            running_mode="video"
        )
        windows = extract_windows_from_video(vpath, detector, seq_len=seq_len, stride=stride, max_frames=max_frames)
        if hasattr(detector, "landmarker") and hasattr(detector.landmarker, "close"):
            detector.landmarker.close()
    finally:
        os.dup2(saved_stderr_fd, 2)
        os.close(saved_stderr_fd)
    return vpath, windows


def build_dataset(
    raw_dir: str = "data/raw_videos",
    out_path: str = "data/processed/dataset.npz",
    seq_len: int = 30,
    stride: int = 5,
    val_ratio: float = 0.2,
    seed: int = 42
):
    rng = np.random.default_rng(seed)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)

    X_train_list, y_train_list = [], []
    X_val_list, y_val_list = [], []

    for cls_name in CLASSES:
        cls_dir = os.path.join(raw_dir, cls_name)
        cls_idx = CLASS_TO_IDX[cls_name]
        if not os.path.isdir(cls_dir):
            print(f"[INFO] Dossier absent : {cls_dir} (création automatique)")
            os.makedirs(cls_dir, exist_ok=True)
            continue

        video_files = []
        for ext in VIDEO_EXTENSIONS:
            video_files.extend(glob.glob(os.path.join(cls_dir, ext)))
        video_files.sort()

        if not video_files:
            print(f"[AVERTISSEMENT] Aucune vidéo trouvée dans {cls_dir}")
            continue

        rng.shuffle(video_files)
        n_val = max(1, int(round(len(video_files) * val_ratio))) if len(video_files) > 1 else 0
        val_videos = set(video_files[:n_val])

        workers = min(os.cpu_count() or 4, 8)
        print(f"[CLASSE {cls_name}] {len(video_files)} vidéos ({len(val_videos)} val, {len(video_files) - len(val_videos)} train) | {workers} workers", flush=True)

        total_v = len(video_files)
        tasks = [(vpath, seq_len, stride, 300) for vpath in video_files]
        with ProcessPoolExecutor(max_workers=workers) as executor:
            futures = {executor.submit(_process_video_worker, t): t[0] for t in tasks}
            for idx_v, fut in enumerate(as_completed(futures), 1):
                vpath, windows = fut.result()
                filled = int(20 * idx_v / total_v)
                bar = "#" * filled + "-" * (20 - filled)
                print(f"\r  [{bar}] {idx_v}/{total_v} | {os.path.basename(vpath):<32} ({len(windows)} win)", end="", flush=True)
                is_val = vpath in val_videos
                for w in windows:
                    if is_val:
                        X_val_list.append(w)
                        y_val_list.append(cls_idx)
                    else:
                        X_train_list.append(w)
                        y_train_list.append(cls_idx)
                        for aug in augment_window(w, rng):
                            X_train_list.append(aug)
                            y_train_list.append(cls_idx)
        print()  # newline after class progress bar

    if not X_train_list:
        print("\n[ERREUR] Aucune fenêtre extraite. Ajoutez des vidéos dans data/raw_videos/<Classe>/ puis relancez.")
        return

    X_train = np.array(X_train_list, dtype=np.float32)
    y_train = np.array(y_train_list, dtype=np.int64)
    X_val = np.array(X_val_list, dtype=np.float32) if X_val_list else np.empty((0, seq_len, TOTAL_FEATURE_DIM), dtype=np.float32)
    y_val = np.array(y_val_list, dtype=np.int64) if y_val_list else np.empty((0,), dtype=np.int64)

    np.savez_compressed(out_path, X_train=X_train, y_train=y_train, X_val=X_val, y_val=y_val)
    print(f"\n[OK] Dataset sauvegardé dans {out_path}")
    print(f"     Train : {X_train.shape} | Val : {X_val.shape}")


if __name__ == "__main__":
    build_dataset()
