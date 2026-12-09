"""
Module model.py
Définition des architectures de Deep Learning (PyTorch) entraînées from scratch (WP5).
- MotionMLP   : Perceptron multicouche sur séquences temporelles normalisées (exigence de base).
- Motion1DCNN : Architecture convolutionnelle 1D temporelle pour extraction de motifs locaux.
- MotionLSTM  : Architecture récurrente bidirectionnelle (Bi-LSTM) pour modélisation séquentielle fine.
"""

import os
from typing import Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F


# Dictionnaire de correspondance des classes
CLASSES = ["Immobile", "Marche", "Course", "Chute"]
CLASS_TO_IDX = {cls_name: idx for idx, cls_name in enumerate(CLASSES)}
IDX_TO_CLASS = {idx: cls_name for idx, cls_name in enumerate(CLASSES)}


class MotionMLP(nn.Module):
    """
    Réseau de neurones MLP from scratch sur séquences temporelles de squelettes normalisés.
    Entrée : (Batch, 30, 33, 2) ou vecteur aplati (Batch, 1980).
    Sortie : logits pour les 4 classes (Immobile, Marche, Course, Chute).
    """

    def __init__(
        self,
        seq_len: int = 30,
        num_landmarks: int = 33,
        num_classes: int = 4,
        dropout: float = 0.3,
        features_per_frame: Optional[int] = None
    ):
        super(MotionMLP, self).__init__()
        self.features_per_frame = features_per_frame or (num_landmarks * 2)
        in_features = seq_len * self.features_per_frame

        self.net = nn.Sequential(
            nn.Linear(in_features, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Dropout(dropout),

            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(dropout),

            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(dropout / 2.0),

            nn.Linear(128, num_classes)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() > 2:
            x = x.reshape(x.size(0), -1)
        return self.net(x)


class Motion1DCNN(nn.Module):
    """
    Modèle CNN-1D temporel pour benchmark et capture des dynamiques locales (vitesse de foulée, à-coups).
    Entrée : (Batch, seq_len, num_landmarks, 2) ou (Batch, seq_len, num_landmarks * 2).
    """

    def __init__(
        self,
        num_landmarks: int = 33,
        num_classes: int = 4,
        dropout: float = 0.25,
        features_per_frame: Optional[int] = None
    ):
        super(Motion1DCNN, self).__init__()
        self.features_per_frame = features_per_frame or (num_landmarks * 2)
        in_channels = self.features_per_frame  # 66 ou 72 canaux par pas de temps

        self.conv1 = nn.Conv1d(in_channels, 64, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm1d(64)
        self.conv2 = nn.Conv1d(64, 128, kernel_size=5, padding=2)
        self.bn2 = nn.BatchNorm1d(128)
        self.conv3 = nn.Conv1d(128, 128, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm1d(128)

        self.pool = nn.AdaptiveAvgPool1d(1)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Sequential(
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(dropout / 2.0),
            nn.Linear(64, num_classes)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 4:
            x = x.reshape(x.size(0), x.size(1), -1)
        # (Batch, seq_len, 66) -> (Batch, 66, seq_len)
        x = x.transpose(1, 2)
        x = F.relu(self.bn1(self.conv1(x)))
        x = self.dropout(F.relu(self.bn2(self.conv2(x))))
        x = F.relu(self.bn3(self.conv3(x)))
        x = self.pool(x).squeeze(-1)
        return self.fc(x)


class MotionLSTM(nn.Module):
    """
    Modèle Bi-LSTM (Long Short-Term Memory bidirectionnel) pour modéliser les transitions
    temporelles longues (ex: début de trébuchement -> chute au sol).
    Entrée : (Batch, seq_len, num_landmarks, 2) ou (Batch, seq_len, num_landmarks * 2).
    """

    def __init__(
        self,
        num_landmarks: int = 33,
        hidden_size: int = 64,
        num_layers: int = 2,
        num_classes: int = 4,
        dropout: float = 0.25,
        features_per_frame: Optional[int] = None
    ):
        super(MotionLSTM, self).__init__()
        self.features_per_frame = features_per_frame or (num_landmarks * 2)
        input_size = self.features_per_frame

        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0
        )
        self.layer_norm = nn.LayerNorm(hidden_size * 2)
        self.classifier = nn.Sequential(
            nn.Linear(hidden_size * 2, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, num_classes)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 4:
            x = x.reshape(x.size(0), x.size(1), -1)
        # out: (Batch, seq_len, hidden_size * 2)
        out, _ = self.lstm(x)
        # Global mean pooling + last step fusion for robust temporal summary
        pooled = out.mean(dim=1)
        pooled = self.layer_norm(pooled)
        return self.classifier(pooled)


MODEL_REGISTRY = {
    "mlp": (MotionMLP, "models/checkpoints/best_motion_mlp.pth", True),
    "cnn1d": (Motion1DCNN, "models/checkpoints/best_motion_cnn1d.pth", False),
    "lstm": (MotionLSTM, "models/checkpoints/best_motion_lstm.pth", False),
}


def load_motion_model(model_type: str = "mlp") -> Tuple[Optional[nn.Module], bool]:
    """
    Charge le modèle PyTorch entraîné selon son type ('mlp', 'cnn1d', 'lstm').
    Retourne (modèle_en_mode_eval, requires_flatten).
    """
    key = model_type.lower().strip()
    if key not in MODEL_REGISTRY:
        raise ValueError(f"Type de modèle inconnu '{model_type}'. Choix : {list(MODEL_REGISTRY.keys())}")

    cls, ckpt_path, flatten = MODEL_REGISTRY[key]
    if not os.path.exists(ckpt_path):
        return None, flatten

    state_dict = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    # Détection automatique de la dimension d'entrée (66 squelette seul ou 72 enrichi)
    if key == "mlp" and "net.0.weight" in state_dict:
        features_per_frame = int(state_dict["net.0.weight"].shape[1]) // 30
    elif key == "cnn1d" and "conv1.weight" in state_dict:
        features_per_frame = int(state_dict["conv1.weight"].shape[1])
    elif key == "lstm" and "lstm.weight_ih_l0" in state_dict:
        features_per_frame = int(state_dict["lstm.weight_ih_l0"].shape[1])
    else:
        features_per_frame = 66

    model = cls(features_per_frame=features_per_frame)
    model.load_state_dict(state_dict)
    model.eval()
    return model, flatten
