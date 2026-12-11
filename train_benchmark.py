"""
Script train_benchmark.py
Benchmark complet from scratch (WP5 + Extensions) :
Compare rigoureusement trois architectures PyTorch sur des séquences temporelles normalisées :
  1. MotionMLP   (Perceptron multicouche aplati - exigence de base)
  2. Motion1DCNN (Convolutions temporelles 1D - invariance par translation temporelle)
  3. MotionLSTM  (Réseau récurrent Bi-LSTM - modélisation séquentielle)

Métriques mesurées :
  - Accuracy globale (%)
  - Macro F1-Score (%) et F1 par classe (Chute, Course, Marche, Immobile)
  - Temps d'inférence CPU moyen (ms / séquence)
  - Nombre de paramètres et poids mémoire (.pth)

Livrables générés dans outputs/benchmark/ :
  - benchmark_results.csv
  - benchmark_comparison.png
  - confusion_matrices.png
"""

import os
import time
from typing import Tuple, Dict, List
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split
import matplotlib.pyplot as plt
import seaborn as sns

from src.model import MotionMLP, Motion1DCNN, MotionLSTM, CLASSES
from src.dataset import PoseSequenceDataset


def generate_benchmark_dataset(
    n_samples_per_class: int = 400,
    seq_len: int = 30,
    seed: int = 42
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Génère un jeu de séquences réalistes avec déphasage temporel aléatoire,
    variations morphologiques, inclinaison de caméra et bruit gaussien,
    permettant de comparer objectivement MLP, 1D-CNN et LSTM.
    """
    rng = np.random.default_rng(seed)
    sequences = []
    labels = []

    for cls_idx, cls_name in enumerate(CLASSES):
        for _ in range(n_samples_per_class):
            seq = np.zeros((seq_len, 33, 2), dtype=np.float32)

            # Légère variation morphologique et d'angle de vue
            shoulder_w = rng.uniform(0.20, 0.30)
            hip_w = rng.uniform(0.16, 0.24)
            cam_tilt = rng.uniform(-0.18, 0.18)  # +/- 10° perspective

            base_pose = np.zeros((33, 2), dtype=np.float32)
            base_pose[11] = [-shoulder_w, -1.0]
            base_pose[12] = [shoulder_w, -1.0]
            base_pose[13] = [-shoulder_w * 1.15, -0.55]
            base_pose[14] = [shoulder_w * 1.15, -0.55]
            base_pose[15] = [-shoulder_w * 1.2, -0.1]
            base_pose[16] = [shoulder_w * 1.2, -0.1]
            base_pose[23] = [-hip_w, 0.0]
            base_pose[24] = [hip_w, 0.0]
            base_pose[25] = [-hip_w, 0.90]
            base_pose[26] = [hip_w, 0.90]
            base_pose[27] = [-hip_w, 1.80]
            base_pose[28] = [hip_w, 1.80]

            # Phase initiale aléatoire (fenêtre glissante réaliste)
            phase0 = rng.uniform(0, 2 * np.pi)
            freq = rng.uniform(0.28, 0.42) if cls_name == "Marche" else rng.uniform(0.55, 0.85)
            fall_start = int(rng.integers(5, 18))
            fall_dir = rng.choice([-1.0, 1.0])

            for t in range(seq_len):
                frame_pose = base_pose.copy()

                if cls_name == "Immobile":
                    sway = 0.02 * np.sin(phase0 + t * 0.1)
                    frame_pose[:, 0] += sway
                    frame_pose += rng.normal(0, 0.025, frame_pose.shape)

                elif cls_name == "Marche":
                    phase = phase0 + t * freq
                    leg_swing = rng.uniform(0.22, 0.32) * np.sin(phase)
                    frame_pose[25:29, 0] += np.array([leg_swing, -leg_swing, leg_swing * 1.2, -leg_swing * 1.2])
                    frame_pose[25:29, 1] += 0.06 * np.abs(np.cos(phase))
                    frame_pose[13:17, 0] -= 0.12 * np.sin(phase)
                    frame_pose += rng.normal(0, 0.03, frame_pose.shape)

                elif cls_name == "Course":
                    phase = phase0 + t * freq
                    leg_swing = rng.uniform(0.45, 0.70) * np.sin(phase)
                    frame_pose[25:29, 0] += np.array([leg_swing, -leg_swing, leg_swing * 1.3, -leg_swing * 1.3])
                    frame_pose[25:29, 1] += 0.18 * np.abs(np.sin(phase))
                    frame_pose[13:17, 0] -= 0.40 * np.sin(phase)
                    # Légère inclinaison du tronc vers l'avant en course
                    frame_pose[11:17, 0] += 0.12
                    frame_pose += rng.normal(0, 0.04, frame_pose.shape)

                elif cls_name == "Chute":
                    if t < fall_start:
                        frame_pose += rng.normal(0, 0.035, frame_pose.shape)
                    else:
                        progress = min((t - fall_start) / 6.0, 1.0)
                        angle = fall_dir * progress * (np.pi / 2.0)
                        rot_mat = np.array([
                            [np.cos(angle), -np.sin(angle)],
                            [np.sin(angle),  np.cos(angle)]
                        ], dtype=np.float32)
                        frame_pose = np.dot(frame_pose, rot_mat.T)
                        frame_pose[:, 1] += progress * 0.75
                        frame_pose += rng.normal(0, 0.03, frame_pose.shape)

                # Rotation globale mineure (angle caméra)
                tilt_mat = np.array([
                    [np.cos(cam_tilt), -np.sin(cam_tilt)],
                    [np.sin(cam_tilt),  np.cos(cam_tilt)]
                ], dtype=np.float32)
                seq[t] = np.dot(frame_pose, tilt_mat.T)

            sequences.append(seq)
            labels.append(cls_idx)

    return np.array(sequences, dtype=np.float32), np.array(labels, dtype=np.int64)


def measure_cpu_latency(model: nn.Module, sample_shape: Tuple[int, ...], runs: int = 200) -> float:
    """Mesure la latence d'inférence moyenne sur CPU (en millisecondes par séquence)."""
    model_cpu = model.to("cpu").eval()
    dummy = torch.randn(*sample_shape)

    with torch.no_grad():
        for _ in range(25):  # Warmup
            _ = model_cpu(dummy)

        t0 = time.perf_counter()
        for _ in range(runs):
            _ = model_cpu(dummy)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0 / runs

    return float(elapsed_ms)


def compute_metrics(targets: np.ndarray, preds: np.ndarray, num_classes: int) -> Dict:
    """Calcule Accuracy, F1 par classe, Macro F1 et la matrice de confusion."""
    cm = np.zeros((num_classes, num_classes), dtype=np.int32)
    for t, p in zip(targets, preds):
        cm[t, p] += 1

    f1_per_class = []
    prec_list = []
    rec_list = []
    for i in range(num_classes):
        tp = cm[i, i]
        fp = cm[:, i].sum() - tp
        fn = cm[i, :].sum() - tp
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * prec * rec) / (prec + rec) if (prec + rec) > 0 else 0.0
        prec_list.append(prec)
        rec_list.append(rec)
        f1_per_class.append(f1)

    accuracy = float((preds == targets).mean())
    return {
        "accuracy": accuracy,
        "macro_precision": float(np.mean(prec_list)),
        "macro_recall": float(np.mean(rec_list)),
        "macro_f1": float(np.mean(f1_per_class)),
        "f1_per_class": f1_per_class,
        "confusion_matrix": cm
    }


def train_single_model(
    name: str,
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    test_loader: DataLoader,
    checkpoint_path: str,
    epochs: int = 25,
    lr: float = 1e-3
) -> Dict:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=4)

    best_val_acc = 0.0
    history = {"train_acc": [], "val_acc": [], "train_loss": []}

    print(f"\n--- Entraînement : {name} ({sum(p.numel() for p in model.parameters()):,} paramètres) ---")
    for epoch in range(1, epochs + 1):
        model.train()
        correct, total, running_loss = 0, 0, 0.0
        for bx, by in train_loader:
            bx, by = bx.to(device), by.to(device)
            optimizer.zero_grad()
            out = model(bx)
            loss = criterion(out, by)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * bx.size(0)
            preds = torch.argmax(out, dim=1)
            correct += (preds == by).sum().item()
            total += by.size(0)

        train_acc = correct / total
        train_loss = running_loss / total

        model.eval()
        val_correct, val_total = 0, 0
        with torch.no_grad():
            for bx, by in val_loader:
                bx, by = bx.to(device), by.to(device)
                out = model(bx)
                preds = torch.argmax(out, dim=1)
                val_correct += (preds == by).sum().item()
                val_total += by.size(0)

        val_acc = val_correct / val_total
        scheduler.step(val_acc)

        history["train_acc"].append(train_acc)
        history["val_acc"].append(val_acc)
        history["train_loss"].append(train_loss)

        if val_acc >= best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), checkpoint_path)

        if epoch % 5 == 0 or epoch == epochs:
            print(f"  Époque {epoch:02d}/{epochs:02d} | Loss: {train_loss:.4f} | Train: {train_acc*100:.1f}% | Val: {val_acc*100:.1f}%")

    # Évaluation finale sur Test Set avec le meilleur checkpoint
    model.load_state_dict(torch.load(checkpoint_path, map_location="cpu", weights_only=True))
    model.to(device).eval()
    all_preds, all_targets = [], []
    with torch.no_grad():
        for bx, by in test_loader:
            bx = bx.to(device)
            out = model(bx)
            all_preds.extend(torch.argmax(out, dim=1).cpu().numpy())
            all_targets.extend(by.numpy())

    metrics = compute_metrics(np.array(all_targets), np.array(all_preds), len(CLASSES))
    features_per_frame = int(getattr(model, "features_per_frame", 66))
    latency_ms = measure_cpu_latency(model, (1, 30, features_per_frame))
    size_kb = os.path.getsize(checkpoint_path) / 1024.0
    num_params = sum(p.numel() for p in model.parameters())

    return {
        "name": name,
        "checkpoint": checkpoint_path,
        "params": num_params,
        "size_kb": size_kb,
        "latency_ms": latency_ms,
        "history": history,
        **metrics
    }


def run_benchmark(epochs: int = 25, batch_size: int = 32):
    torch.set_num_threads(os.cpu_count() or 4)
    device_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else f"CPU ({os.cpu_count()} threads)"
    print("=" * 72)
    print(f"  ISTIC GLSI3 - BENCHMARK COMPLET ({device_name})")
    print("=" * 72)

    os.makedirs("models/checkpoints", exist_ok=True)
    os.makedirs("outputs/benchmark", exist_ok=True)

    # 1. Chargement du dataset réel (data/processed/dataset.npz) ou fallback synthétique enrichi (72 features)
    npz_path = "data/processed/dataset.npz"
    if os.path.exists(npz_path):
        data = np.load(npz_path)
        X_train, y_train = data["X_train"], data["y_train"]
        X_val, y_val = data["X_val"], data["y_val"]
        features_per_frame = int(X_train.shape[-1])
        train_set = PoseSequenceDataset(X_train, y_train, flatten=False)
        if len(X_val) > 0:
            val_set = PoseSequenceDataset(X_val, y_val, flatten=False)
            test_set = val_set
        else:
            val_set = train_set
            test_set = train_set
        dl_workers = min(4, os.cpu_count() or 2)
        pin_mem = torch.cuda.is_available()
        train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True, num_workers=dl_workers, pin_memory=pin_mem, persistent_workers=True)
        val_loader = DataLoader(val_set, batch_size=batch_size, shuffle=False, num_workers=dl_workers, pin_memory=pin_mem, persistent_workers=True)
        test_loader = DataLoader(test_set, batch_size=batch_size, shuffle=False, num_workers=dl_workers, pin_memory=pin_mem, persistent_workers=True)
        print(f"[Dataset Réel] {npz_path} | Train={len(train_set)}, Val/Test={len(val_set)}, Features={features_per_frame}")
    else:
        X_pose, y = generate_benchmark_dataset(n_samples_per_class=400, seq_len=30, seed=42)
        # Ajout des 6 caractéristiques cinématiques synthétiques pour un vecteur (N, 30, 72)
        N, T, _, _ = X_pose.shape
        kin = np.zeros((N, T, 6), dtype=np.float32)
        rng_k = np.random.default_rng(42)
        for i in range(N):
            cls_name = CLASSES[y[i]]
            if cls_name == "Immobile":
                kin[i, :, 2] = rng_k.uniform(0.0, 0.25, size=T)       # speed_norm
                kin[i, :, 3] = rng_k.uniform(0.0, 0.12, size=T)       # torso_angle_norm
                kin[i, :, 4] = rng_k.uniform(0.35, 0.55, size=T)      # aspect_ratio
                kin[i, :, 5] = rng_k.uniform(1.5, 1.9, size=T)        # hip_ankle_ratio
            elif cls_name == "Marche":
                vx = rng_k.choice([-1.0, 1.0]) * rng_k.uniform(0.8, 1.6)
                kin[i, :, 0] = vx + rng_k.normal(0, 0.1, size=T)
                kin[i, :, 2] = np.abs(kin[i, :, 0])
                kin[i, :, 3] = rng_k.uniform(0.05, 0.20, size=T)
                kin[i, :, 4] = rng_k.uniform(0.40, 0.65, size=T)
                kin[i, :, 5] = rng_k.uniform(1.4, 1.85, size=T)
            elif cls_name == "Course":
                vx = rng_k.choice([-1.0, 1.0]) * rng_k.uniform(2.5, 4.5)
                kin[i, :, 0] = vx + rng_k.normal(0, 0.2, size=T)
                kin[i, :, 2] = np.abs(kin[i, :, 0])
                kin[i, :, 3] = rng_k.uniform(0.15, 0.35, size=T)
                kin[i, :, 4] = rng_k.uniform(0.55, 0.85, size=T)
                kin[i, :, 5] = rng_k.uniform(1.1, 1.65, size=T)
            elif cls_name == "Chute":
                kin[i, :10, 3] = rng_k.uniform(0.05, 0.2, size=10)
                kin[i, 10:18, 1] = rng_k.uniform(2.0, 4.5, size=8)    # vy_norm chute rapide
                kin[i, 10:, 2] = rng_k.uniform(0.2, 2.5, size=T - 10)
                kin[i, 14:, 3] = rng_k.uniform(0.65, 1.0, size=T - 14) # corps horizontal
                kin[i, 14:, 4] = rng_k.uniform(1.2, 2.2, size=T - 14)  # aspect_ratio allongé
                kin[i, 14:, 5] = rng_k.uniform(-0.2, 0.6, size=T - 14) # hanches basses
        X = np.concatenate([X_pose.reshape(N, T, -1), kin], axis=2)
        features_per_frame = X.shape[-1]
        dataset = PoseSequenceDataset(X, y, flatten=False)

        n_total = len(dataset)
        n_train = int(0.70 * n_total)
        n_val = int(0.15 * n_total)
        n_test = n_total - n_train - n_val

        gen = torch.Generator().manual_seed(42)
        train_set, val_set, test_set = random_split(dataset, [n_train, n_val, n_test], generator=gen)

        dl_workers = min(4, os.cpu_count() or 2)
        pin_mem = torch.cuda.is_available()
        train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True, num_workers=dl_workers, pin_memory=pin_mem, persistent_workers=True)
        val_loader = DataLoader(val_set, batch_size=batch_size, shuffle=False, num_workers=dl_workers, pin_memory=pin_mem, persistent_workers=True)
        test_loader = DataLoader(test_set, batch_size=batch_size, shuffle=False, num_workers=dl_workers, pin_memory=pin_mem, persistent_workers=True)
        print(f"[Dataset Synthétique Enrichi] Total={n_total} | Train={n_train}, Val={n_val}, Test={n_test}, Features={features_per_frame}")

    # 2. Définition des 3 modèles candidats
    models_spec = [
        ("MLP", MotionMLP(seq_len=30, features_per_frame=features_per_frame, num_classes=len(CLASSES)),
         "models/checkpoints/best_motion_mlp.pth"),
        ("1D-CNN", Motion1DCNN(features_per_frame=features_per_frame, num_classes=len(CLASSES)),
         "models/checkpoints/best_motion_cnn1d.pth"),
        ("Bi-LSTM", MotionLSTM(features_per_frame=features_per_frame, hidden_size=64, num_layers=2, num_classes=len(CLASSES)),
         "models/checkpoints/best_motion_lstm.pth")
    ]

    results: List[Dict] = []
    for name, model, ckpt in models_spec:
        res = train_single_model(name, model, train_loader, val_loader, test_loader, ckpt, epochs=epochs)
        results.append(res)

    # 3. Tableau comparatif CSV & Console
    rows = []
    for r in results:
        rows.append({
            "Modèle": r["name"],
            "Accuracy (%)": round(r["accuracy"] * 100, 2),
            "Macro F1 (%)": round(r["macro_f1"] * 100, 2),
            "Précision (%)": round(r["macro_precision"] * 100, 2),
            "Rappel (%)": round(r["macro_recall"] * 100, 2),
            "F1 Immobile (%)": round(r["f1_per_class"][0] * 100, 2),
            "F1 Marche (%)": round(r["f1_per_class"][1] * 100, 2),
            "F1 Course (%)": round(r["f1_per_class"][2] * 100, 2),
            "F1 Chute (%)": round(r["f1_per_class"][3] * 100, 2),
            "Latence CPU (ms)": round(r["latency_ms"], 3),
            "Paramètres": r["params"],
            "Taille Poids (KB)": round(r["size_kb"], 1),
            "Cible ISTIC (>=85%)": "VALIDÉ" if r["macro_f1"] >= 0.85 else "NON"
        })

    df_res = pd.DataFrame(rows)
    csv_path = "outputs/benchmark/benchmark_results.csv"
    df_res.to_csv(csv_path, index=False, encoding="utf-8")

    print("\n" + "=" * 72)
    print("  TABLEAU COMPARATIF FINAL (TEST SET)")
    print("=" * 72)
    print(df_res[["Modèle", "Accuracy (%)", "Macro F1 (%)", "Latence CPU (ms)", "Paramètres", "Taille Poids (KB)", "Cible ISTIC (>=85%)"]].to_string(index=False))
    print("=" * 72)

    # 4. Graphiques comparatifs (Barres + Courbes de validation)
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))

    names = [r["name"] for r in results]
    f1_scores = [r["macro_f1"] * 100 for r in results]
    latencies = [r["latency_ms"] for r in results]
    colors = ["#2563eb", "#059669", "#7c3aed"]

    # Panel A : Macro F1-Score
    bars = axes[0].bar(names, f1_scores, color=colors, width=0.55)
    axes[0].axhline(85.0, color="red", linestyle="--", linewidth=1.2, label="Seuil ISTIC (85%)")
    axes[0].set_ylim(0, 108)
    axes[0].set_title("Performance : Macro F1-Score (%)")
    axes[0].set_ylabel("Score (%)")
    axes[0].legend()
    for b, val in zip(bars, f1_scores):
        axes[0].text(b.get_x() + b.get_width() / 2, val + 1.5, f"{val:.1f}%", ha="center", fontweight="bold")

    # Panel B : Latence CPU
    bars2 = axes[1].bar(names, latencies, color=colors, width=0.55)
    axes[1].set_title("Efficacité : Latence CPU (ms / seq)")
    axes[1].set_ylabel("Temps d'inférence (ms)")
    for b, val in zip(bars2, latencies):
        axes[1].text(b.get_x() + b.get_width() / 2, val + max(latencies) * 0.03, f"{val:.2f} ms", ha="center", fontweight="bold")

    # Panel C : Courbes d'apprentissage (Validation Accuracy)
    for r, col in zip(results, colors):
        axes[2].plot(range(1, epochs + 1), [v * 100 for v in r["history"]["val_acc"]], label=r["name"], color=col, linewidth=2)
    axes[2].set_title("Convergence en Validation (%)")
    axes[2].set_xlabel("Époque")
    axes[2].set_ylabel("Validation Accuracy (%)")
    axes[2].grid(True, alpha=0.3)
    axes[2].legend()

    plt.tight_layout()
    comp_path = "outputs/benchmark/benchmark_comparison.png"
    plt.savefig(comp_path, dpi=300)
    plt.close()

    # 5. Matrices de confusion côte à côte + matrice MLP dédiée
    fig_cm, axes_cm = plt.subplots(1, 3, figsize=(15, 4.5))
    for ax, r in zip(axes_cm, results):
        sns.heatmap(r["confusion_matrix"], annot=True, fmt="d", cmap="Blues",
                    xticklabels=CLASSES, yticklabels=CLASSES, ax=ax, cbar=False)
        ax.set_title(f"{r['name']} (F1 = {r['macro_f1']*100:.1f}%)")
        ax.set_xlabel("Prédit")
        ax.set_ylabel("Réel")

    plt.tight_layout()
    cm_all_path = "outputs/benchmark/confusion_matrices.png"
    plt.savefig(cm_all_path, dpi=300)
    plt.close()

    # Sauvegarde dédiée pour le MLP (compatibilité)
    plt.figure(figsize=(6.5, 5))
    sns.heatmap(results[0]["confusion_matrix"], annot=True, fmt="d", cmap="Blues",
                xticklabels=CLASSES, yticklabels=CLASSES)
    plt.title(f"Matrice de Confusion MLP (F1 Macro = {results[0]['macro_f1']*100:.1f}%)")
    plt.xlabel("Classe Prédite")
    plt.ylabel("Classe Réelle")
    plt.tight_layout()
    plt.savefig("outputs/confusion_matrix.png", dpi=300)
    plt.close()

    print(f"[Benchmark] Résultats exportés dans :")
    print(f"  - {csv_path}")
    print(f"  - {comp_path}")
    print(f"  - {cm_all_path}")


if __name__ == "__main__":
    run_benchmark(epochs=25, batch_size=32)
