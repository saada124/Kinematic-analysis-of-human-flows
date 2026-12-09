"""
Module dataset.py
Normalisation géométrique et gestion des séquences temporelles de squelettes (WP5).
- Normalisation spatiale : centrage sur les hanches, mise à l'échelle par la longueur du tronc
- Buffer temporel de 30 frames glissantes pour l'inférence temps réel
- Dataset PyTorch pour l'entraînement et l'évaluation sans fuite de données
"""

from typing import List, Dict, Tuple, Optional
from collections import deque
import numpy as np
import torch
from torch.utils.data import Dataset
from src.pose_detector import PoseDetector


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

    # Centre des hanches
    mid_hip = (pts[PoseDetector.LEFT_HIP] + pts[PoseDetector.RIGHT_HIP]) / 2.0

    # Milieu des épaules
    mid_sh = (pts[PoseDetector.LEFT_SHOULDER] + pts[PoseDetector.RIGHT_SHOULDER]) / 2.0

    # Longueur du tronc (facteur d'échelle)
    torso_scale = float(np.linalg.norm(mid_sh - mid_hip))
    if torso_scale < 5.0:  # Garde-fou division par zéro / détection dégradée
        torso_scale = 100.0

    # Centrage et mise à l'échelle
    pts_normalized = (pts - mid_hip) / torso_scale
    return pts_normalized


class SequenceBuffer:
    """
    Buffer glissant conservant les 30 dernières frames pour l'inférence temps réel du MLP.
    """

    def __init__(self, seq_len: int = 30):
        self.seq_len = seq_len
        self.buffer = deque(maxlen=seq_len)

    def add(self, pose: List[Dict[str, float]], frame_shape: Tuple[int, int]):
        norm_pose = normalize_pose_landmarks(pose, frame_shape)  # (33, 2)
        self.buffer.append(norm_pose)

    def is_ready(self) -> bool:
        return len(self.buffer) == self.seq_len

    def get_tensor(self, flatten: bool = True) -> Optional[torch.Tensor]:
        if not self.is_ready():
            return None
        # Shape: (1, 30, 33, 2) ou aplati (1, 1980)
        arr = np.array(self.buffer, dtype=np.float32)
        tensor = torch.tensor(arr).unsqueeze(0)
        if flatten:
            tensor = tensor.view(1, -1)
        return tensor

    def clear(self):
        self.buffer.clear()


class PoseSequenceDataset(Dataset):
    """
    Dataset PyTorch pour charger les séquences de poses labellisées.
    X: (N, 30, 33, 2) ou aplati (N, 1980)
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
