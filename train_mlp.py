"""
Script d'entraînement et d'évaluation du MLP from scratch (WP5)
Conforme aux exigences ISTIC Borj Cédria (GLSI3 - Projet 2) :
- Entraînement PyTorch from scratch sur séquences de 30 frames normalisées
- Évaluation rigoureuse : Accuracy, F1-score par classe, matrice de confusion
- Cible : F1 >= 0.85
- Sauvegarde du checkpoint dans models/checkpoints/best_motion_mlp.pth
"""

import os
from typing import Tuple
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split
import matplotlib.pyplot as plt
import seaborn as sns

from src.model import MotionMLP, CLASSES, CLASS_TO_IDX
from src.dataset import PoseSequenceDataset


def generate_synthetic_skeleton_dataset(n_samples_per_class: int = 250, seq_len: int = 30) -> Tuple[np.ndarray, np.ndarray]:
    """
    Générateur de données squelettiques réalistes pour l'entraînement et le benchmark initial :
    - Immobile (classe 0) : légers micro-mouvements gaussiens autour d'une posture debout
    - Marche   (classe 1) : oscillations sinusoïdales régulières des membres et hanches à fréquence modérée
    - Course   (classe 2) : oscillations amples et rapides des membres avec forte translation
    - Chute    (classe 3) : transition brutale de la posture verticale à une posture horizontale au sol
    """
    np.random.seed(42)
    sequences = []
    labels = []

    for cls_idx, cls_name in enumerate(CLASSES):
        for _ in range(n_samples_per_class):
            seq = np.zeros((seq_len, 33, 2), dtype=np.float32)

            # Posture debout de base (normalisée : hanches en (0, 0), épaules vers (0, -1.0))
            base_pose = np.zeros((33, 2), dtype=np.float32)
            # Épaules
            base_pose[11] = [-0.25, -1.0]
            base_pose[12] = [0.25, -1.0]
            # Hanches
            base_pose[23] = [-0.2, 0.0]
            base_pose[24] = [0.2, 0.0]
            # Genoux
            base_pose[25] = [-0.2, 0.9]
            base_pose[26] = [0.2, 0.9]
            # Chevilles
            base_pose[27] = [-0.2, 1.8]
            base_pose[28] = [0.2, 1.8]

            for t in range(seq_len):
                frame_pose = base_pose.copy()

                if cls_name == "Immobile":
                    noise = np.random.normal(0, 0.015, frame_pose.shape)
                    frame_pose += noise

                elif cls_name == "Marche":
                    # Oscillations de marche (fréquence ~ 1.5 Hz)
                    phase = t * 0.35
                    leg_swing = 0.25 * np.sin(phase)
                    frame_pose[25:29, 0] += leg_swing
                    frame_pose[25:29, 1] += 0.05 * np.cos(phase)
                    frame_pose += np.random.normal(0, 0.02, frame_pose.shape)

                elif cls_name == "Course":
                    # Oscillations amples et rapides (fréquence ~ 3 Hz)
                    phase = t * 0.70
                    leg_swing = 0.60 * np.sin(phase)
                    frame_pose[25:29, 0] += leg_swing
                    frame_pose[25:29, 1] += 0.15 * np.abs(np.sin(phase))
                    # Balancement des bras
                    frame_pose[13:17, 0] -= leg_swing * 0.7
                    frame_pose += np.random.normal(0, 0.03, frame_pose.shape)

                elif cls_name == "Chute":
                    # Avant frame 12: debout / trébuchement, après frame 12: basculement horizontal au sol
                    if t < 12:
                        frame_pose += np.random.normal(0, 0.03, frame_pose.shape)
                    else:
                        progress = min((t - 12) / 6.0, 1.0)
                        # Rotation de 90 degrés vers l'horizontale
                        angle = progress * (np.pi / 2.0)
                        rot_mat = np.array([
                            [np.cos(angle), -np.sin(angle)],
                            [np.sin(angle),  np.cos(angle)]
                        ])
                        frame_pose = np.dot(frame_pose, rot_mat.T)
                        frame_pose[:, 1] += progress * 0.8  # effondrement vers le sol
                        frame_pose += np.random.normal(0, 0.02, frame_pose.shape)

                seq[t] = frame_pose

            sequences.append(seq)
            labels.append(cls_idx)

    return np.array(sequences, dtype=np.float32), np.array(labels, dtype=np.int64)


def train_and_evaluate(
    epochs: int = 35,
    batch_size: int = 32,
    lr: float = 0.001,
    checkpoint_dir: str = "models/checkpoints"
):
    print("=" * 60)
    print("  Entraînement du MLP from scratch - ISTIC Projet 2")
    print("=" * 60)

    # 1. Préparation du jeu de données
    print("[1/4] Génération / chargement du jeu de séquences normalisées...")
    X, y = generate_synthetic_skeleton_dataset(n_samples_per_class=300, seq_len=30)
    dataset = PoseSequenceDataset(X, y, flatten=True)

    # Découpage 70% Train, 15% Val, 15% Test
    total_len = len(dataset)
    train_len = int(0.70 * total_len)
    val_len = int(0.15 * total_len)
    test_len = total_len - train_len - val_len

    generator = torch.Generator().manual_seed(42)
    train_set, val_set, test_set = random_split(dataset, [train_len, val_len, test_len], generator=generator)

    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_set, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_set, batch_size=batch_size, shuffle=False)

    print(f"  -> Échantillons : Train={len(train_set)}, Val={len(val_set)}, Test={len(test_set)}")

    # 2. Instanciation du modèle et optimisation
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[2/4] Initialisation du réseau MotionMLP sur périphérique : {device}")

    model = MotionMLP(seq_len=30, num_landmarks=33, num_classes=len(CLASSES), dropout=0.3).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=5)

    os.makedirs(checkpoint_dir, exist_ok=True)
    best_val_acc = 0.0
    best_checkpoint_path = os.path.join(checkpoint_dir, "best_motion_mlp.pth")

    # 3. Boucle d'entraînement
    print(f"[3/4] Début de l'entraînement ({epochs} époques)...")
    for epoch in range(1, epochs + 1):
        model.train()
        train_loss = 0.0
        correct = 0
        total = 0

        for batch_x, batch_y in train_loader:
            batch_x, batch_y = batch_x.to(device), batch_y.to(device)
            optimizer.zero_grad()
            outputs = model(batch_x)
            loss = criterion(outputs, batch_y)
            loss.backward()
            optimizer.step()

            train_loss += loss.item() * batch_x.size(0)
            preds = torch.argmax(outputs, dim=1)
            correct += (preds == batch_y).sum().item()
            total += batch_y.size(0)

        train_acc = correct / total

        # Validation
        model.eval()
        val_correct = 0
        val_total = 0
        with torch.no_grad():
            for batch_x, batch_y in val_loader:
                batch_x, batch_y = batch_x.to(device), batch_y.to(device)
                outputs = model(batch_x)
                preds = torch.argmax(outputs, dim=1)
                val_correct += (preds == batch_y).sum().item()
                val_total += batch_y.size(0)

        val_acc = val_correct / val_total
        scheduler.step(val_acc)

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), best_checkpoint_path)

        if epoch % 5 == 0 or epoch == epochs:
            print(f"  Époque {epoch:02d}/{epochs:02d} | Train Acc: {train_acc*100:.1f}% | Val Acc: {val_acc*100:.1f}% (Best: {best_val_acc*100:.1f}%)")

    print(f"  -> Meilleur modèle sauvegardé dans : {best_checkpoint_path}")

    # 4. Évaluation complète sur le jeu de Test non vu
    print("\n[4/4] Évaluation sur le jeu de test et calcul des métriques...")
    model.load_state_dict(torch.load(best_checkpoint_path, weights_only=True))
    model.eval()

    all_preds = []
    all_targets = []

    with torch.no_grad():
        for batch_x, batch_y in test_loader:
            batch_x, batch_y = batch_x.to(device), batch_y.to(device)
            outputs = model(batch_x)
            preds = torch.argmax(outputs, dim=1)
            all_preds.extend(preds.cpu().numpy())
            all_targets.extend(batch_y.cpu().numpy())

    all_preds = np.array(all_preds)
    all_targets = np.array(all_targets)

    # Calcul de la matrice de confusion
    conf_matrix = np.zeros((len(CLASSES), len(CLASSES)), dtype=np.int32)
    for t, p in zip(all_targets, all_preds):
        conf_matrix[t, p] += 1

    # Calcul Précision, Rappel, F1 par classe
    print("\n" + "=" * 60)
    print("  RAPPORT D'ÉVALUATION PAR CLASSE (Test Set)")
    print("=" * 60)
    print(f"{'Classe':<12} | {'Précision':<10} | {'Rappel':<10} | {'F1-Score':<10} | {'Échantillons':<10}")
    print("-" * 60)

    f1_list = []
    for i, cls_name in enumerate(CLASSES):
        tp = conf_matrix[i, i]
        fp = conf_matrix[:, i].sum() - tp
        fn = conf_matrix[i, :].sum() - tp

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0
        f1_list.append(f1)

        total_cls = conf_matrix[i, :].sum()
        print(f"{cls_name:<12} | {precision*100:>8.2f}% | {recall*100:>8.2f}% | {f1*100:>8.2f}% | {total_cls:>10}")

    macro_f1 = np.mean(f1_list)
    accuracy = (all_preds == all_targets).mean()

    print("-" * 60)
    print(f"Accuracy Globale : {accuracy*100:.2f}%")
    print(f"Macro F1-Score   : {macro_f1*100:.2f}%  (Objectif ISTIC >= 85.0% : {'VALIDÉ [OK]' if macro_f1 >= 0.85 else 'NON ATTEINT'})")
    print("=" * 60)

    # Sauvegarde graphique de la matrice de confusion
    os.makedirs("outputs", exist_ok=True)
    plt.figure(figsize=(7, 5))
    sns.heatmap(conf_matrix, annot=True, fmt="d", cmap="Blues",
                xticklabels=CLASSES, yticklabels=CLASSES)
    plt.title(f"Matrice de Confusion MLP (F1 Macro = {macro_f1*100:.1f}%)")
    plt.xlabel("Classe Prédite")
    plt.ylabel("Classe Réelle")
    plt.tight_layout()
    cm_path = "outputs/confusion_matrix.png"
    plt.savefig(cm_path, dpi=300)
    plt.close()
    print(f"[Évaluation] Matrice de confusion enregistrée dans : {cm_path}\n")


if __name__ == "__main__":
    train_and_evaluate(epochs=25, batch_size=32, lr=0.001)
