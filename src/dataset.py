"""
Module dataset.py
Normalisation géométrique, extraction de caractéristiques cinématiques
et gestion des séquences temporelles de squelettes (WP5).
- Normalisation spatiale : centrage sur les hanches, mise à l'échelle par la longueur du tronc
- Caractéristiques cinématiques invariantes à l'échelle (6 valeurs/frame) :
    [vx_norm, vy_norm, speed_norm, torso_angle_norm, aspect_ratio, hip_ankle_ratio]
- Buffer temporel de 30 frames glissantes pour l'inférence temps réel
- Dataset PyTorch pour l'entraînement et l'évaluation sans fuite de données
"""

from typing import List, Dict, Tuple, Optional
from collections import deque
import numpy as np
import torch
from torch.utils.data import Dataset
from src.pose_detector import PoseDetector


KINEMATIC_DIM = 6
POSE_DIM = 33 * 2
TOTAL_FEATURE_DIM = POSE_DIM + KINEMATIC_DIM  # 72


def normalize_pose_landmarks(pose: List[Dict[str, float]], frame_shape: Tuple[int, int]) -> np.ndarray:
    """
    Normalise les 33 repères anatomiques pour garantir l'invariance par translation et échelle :
    1. Conversion des coordonnées normalisées [0, 1] en pixels.
    2. Centrage par soustraction du centre des hanches.
    3. Mise à l'échelle par division par la hauteur du tronc (épaules - hanches).

    Retourne un tableau numpy (33, 2).
    """
    h, w = frame_shape[:2]
    pts = np.zeros((33, 2), dtype=np.float32)
    for i, lm in enumerate(pose):
        pts[i, 0] = lm["x"] * w
        pts[i, 1] = lm["y"] * h

    mid_hip = (pts[PoseDetector.LEFT_HIP] + pts[PoseDetector.RIGHT_HIP]) / 2.0
    mid_sh = (pts[PoseDetector.LEFT_SHOULDER] + pts[PoseDetector.RIGHT_SHOULDER]) / 2.0

    torso_scale = float(np.linalg.norm(mid_sh - mid_hip))
    if torso_scale < 5.0:
        torso_scale = 100.0

    pts_normalized = (pts - mid_hip) / torso_scale
    return pts_normalized


def extract_frame_kinematics(
    pose: List[Dict[str, float]],
    frame_shape: Tuple[int, ...],
    prev_mid_hip: Optional[np.ndarray] = None,
    fps: float = 25.0
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Extrait 6 caractéristiques cinématiques invariantes à l'échelle pour une frame :
      [vx_norm, vy_norm, speed_norm, torso_angle_norm, aspect_ratio, hip_ankle_ratio]
    Retourne (kin_vec (6,), curr_mid_hip (2,)).
    """
    h, w = frame_shape[:2]
    pts = np.zeros((33, 2), dtype=np.float32)
    for i, lm in enumerate(pose):
        pts[i, 0] = lm["x"] * w
        pts[i, 1] = lm["y"] * h

    mid_hip = (pts[PoseDetector.LEFT_HIP] + pts[PoseDetector.RIGHT_HIP]) / 2.0
    mid_sh = (pts[PoseDetector.LEFT_SHOULDER] + pts[PoseDetector.RIGHT_SHOULDER]) / 2.0
    mid_ankle = (pts[PoseDetector.LEFT_ANKLE] + pts[PoseDetector.RIGHT_ANKLE]) / 2.0

    torso_scale = float(np.linalg.norm(mid_sh - mid_hip))
    if torso_scale < 5.0:
        torso_scale = 100.0

    # Vitesse normalisée par la taille du tronc (en torso_scale / seconde)
    dt = 1.0 / max(float(fps), 1.0)
    if prev_mid_hip is not None:
        vx_norm = float(np.clip(((mid_hip[0] - prev_mid_hip[0]) / torso_scale) / dt, -10.0, 10.0))
        vy_norm = float(np.clip(((mid_hip[1] - prev_mid_hip[1]) / torso_scale) / dt, -10.0, 10.0))
    else:
        vx_norm, vy_norm = 0.0, 0.0
    speed_norm = float(np.hypot(vx_norm, vy_norm))

    # Inclinaison du tronc normalisée [0, 1] (0 = vertical, 1 = horizontal)
    dx = abs(float(mid_sh[0] - mid_hip[0]))
    dy = abs(float(mid_sh[1] - mid_hip[1]))
    torso_angle_norm = float(np.degrees(np.arctan2(dx, dy + 1e-6)) / 90.0)

    # Ratio largeur / hauteur du corps
    vis_xs = [lm["x"] * w for lm in pose[11:] if lm.get("visibility", 1.0) > 0.3]
    vis_ys = [lm["y"] * h for lm in pose[11:] if lm.get("visibility", 1.0) > 0.3]
    if len(vis_xs) >= 4:
        bw = max(vis_xs) - min(vis_xs)
        bh = max(vis_ys) - min(vis_ys)
        aspect_ratio = float(np.clip(bw / (bh + 1e-6), 0.0, 3.0))
    else:
        aspect_ratio = 0.5

    # Ratio hauteur hanches-chevilles / tronc (diminue lors d'une chute ou d'un effondrement)
    hip_ankle_ratio = float(np.clip((mid_ankle[1] - mid_hip[1]) / torso_scale, -1.0, 3.0))

    kin_vec = np.array(
        [vx_norm, vy_norm, speed_norm, torso_angle_norm, aspect_ratio, hip_ankle_ratio],
        dtype=np.float32
    )
    return kin_vec, mid_hip


def extract_frame_features(
    pose: List[Dict[str, float]],
    frame_shape: Tuple[int, ...],
    prev_mid_hip: Optional[np.ndarray] = None,
    fps: float = 25.0
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Combine les 66 coordonnées normalisées et les 6 caractéristiques cinématiques -> vecteur (72,).
    Retourne (feat_72, curr_mid_hip).
    """
    norm_pose = normalize_pose_landmarks(pose, frame_shape).reshape(-1)
    kin_vec, curr_mid_hip = extract_frame_kinematics(pose, frame_shape, prev_mid_hip=prev_mid_hip, fps=fps)
    return np.concatenate([norm_pose, kin_vec], axis=0), curr_mid_hip


class SequenceBuffer:
    """
    Buffer glissant conservant les 30 dernières frames pour l'inférence temps réel.
    Supporte le mode squelette seul (66) et le mode enrichi cinématique (72).
    """

    def __init__(self, seq_len: int = 30, fps: float = 25.0):
        self.seq_len = seq_len
        self.fps = fps
        self.buffer = deque(maxlen=seq_len)
        self.kin_buffer = deque(maxlen=seq_len)
        self._prev_mid_hip: Optional[np.ndarray] = None

    def add(self, pose: List[Dict[str, float]], frame_shape: Tuple[int, int]):
        norm_pose = normalize_pose_landmarks(pose, frame_shape)  # (33, 2)
        kin_vec, curr_mid_hip = extract_frame_kinematics(
            pose, frame_shape, prev_mid_hip=self._prev_mid_hip, fps=self.fps
        )
        self._prev_mid_hip = curr_mid_hip
        self.buffer.append(norm_pose)
        self.kin_buffer.append(kin_vec)

    def is_ready(self) -> bool:
        return len(self.buffer) == self.seq_len

    def get_tensor(self, flatten: bool = True, include_kinematics: bool = False) -> Optional[torch.Tensor]:
        if not self.is_ready():
            return None

        if include_kinematics:
            pose_arr = np.array(self.buffer, dtype=np.float32).reshape(self.seq_len, -1)  # (30, 66)
            kin_arr = np.array(self.kin_buffer, dtype=np.float32)  # (30, 6)
            arr = np.concatenate([pose_arr, kin_arr], axis=1)  # (30, 72)
        else:
            arr = np.array(self.buffer, dtype=np.float32)  # (30, 33, 2)

        tensor = torch.tensor(arr).unsqueeze(0)
        if flatten:
            tensor = tensor.view(1, -1)
        return tensor

    def clear(self):
        self.buffer.clear()
        self.kin_buffer.clear()
        self._prev_mid_hip = None


class PoseSequenceDataset(Dataset):
    """
    Dataset PyTorch pour charger les séquences de poses labellisées.
    X: (N, 30, 33, 2), (N, 30, 72), ou aplati (N, 1980) / (N, 2160)
    y: (N,) indices entiers des classes (0..3)
    """

    def __init__(self, sequences: np.ndarray, labels: np.ndarray, flatten: bool = True):
        self.labels = torch.tensor(labels, dtype=torch.long)
        if flatten:
            self.sequences = torch.tensor(sequences, dtype=torch.float32).view(len(sequences), -1)
        else:
            self.sequences = torch.tensor(sequences, dtype=torch.float32)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.sequences[idx], self.labels[idx]
