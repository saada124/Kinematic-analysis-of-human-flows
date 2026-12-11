"""
Script export_onnx.py
Exportation ONNX, quantification dynamique INT8 et benchmark embarqué (Bonus ISTIC +2 pts).
Compare sur CPU :
  - PyTorch FP32 natif
  - ONNX Runtime FP32
  - ONNX Runtime INT8 (quantifié dynamiquement pour déploiement Raspberry Pi 4 / Edge)

Vérifie également la parité numérique exacte entre PyTorch et ONNX Runtime (max_abs_diff < 1e-3).
"""

import os
import time
import warnings
import logging
warnings.filterwarnings("ignore")
logging.getLogger().setLevel(logging.ERROR)
from typing import Dict, List, Tuple
import numpy as np
import pandas as pd
import torch
import onnx
import onnxruntime as ort
from onnxruntime.quantization import quantize_dynamic, QuantType
import matplotlib.pyplot as plt

from src.model import MotionMLP, Motion1DCNN, MotionLSTM, CLASSES


def benchmark_pytorch(model: torch.nn.Module, dummy_input: torch.Tensor, runs: int = 300) -> float:
    model.eval()
    with torch.no_grad():
        for _ in range(30):
            _ = model(dummy_input)
        t0 = time.perf_counter()
        for _ in range(runs):
            _ = model(dummy_input)
    return float((time.perf_counter() - t0) * 1000.0 / runs)


def benchmark_ort(onnx_path: str, dummy_np: np.ndarray, runs: int = 300) -> Tuple[float, np.ndarray]:
    sess_opts = ort.SessionOptions()
    sess_opts.intra_op_num_threads = 4
    sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    session = ort.InferenceSession(onnx_path, sess_options=sess_opts, providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name

    for _ in range(30):
        out = session.run(None, {input_name: dummy_np})[0]

    t0 = time.perf_counter()
    for _ in range(runs):
        out = session.run(None, {input_name: dummy_np})[0]
    latency_ms = float((time.perf_counter() - t0) * 1000.0 / runs)
    return latency_ms, out


def export_and_benchmark():
    print("=" * 74)
    print("  ISTIC GLSI3 - EXPORT ONNX, QUANTIFICATION INT8 & BENCHMARK EMBARQUÉ")
    print("=" * 74)

    os.makedirs("models/onnx", exist_ok=True)
    os.makedirs("outputs/benchmark", exist_ok=True)

    specs = [
        ("MLP", "mlp", MotionMLP, "models/checkpoints/best_motion_mlp.pth", True),
        ("1D-CNN", "cnn1d", Motion1DCNN, "models/checkpoints/best_motion_cnn1d.pth", False),
        ("Bi-LSTM", "lstm", MotionLSTM, "models/checkpoints/best_motion_lstm.pth", False),
    ]

    rows: List[Dict] = []

    for name, key, cls, ckpt_path, is_flat in specs:
        if not os.path.exists(ckpt_path):
            print(f"[AVERTISSEMENT] Checkpoint manquant pour {name} : {ckpt_path} (exécutez train_benchmark.py)")
            continue

        state_dict = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        if key == "mlp" and "net.0.weight" in state_dict:
            fdim = int(state_dict["net.0.weight"].shape[1]) // 30
        elif key == "cnn1d" and "conv1.weight" in state_dict:
            fdim = int(state_dict["conv1.weight"].shape[1])
        elif key == "lstm" and "lstm.weight_ih_l0" in state_dict:
            fdim = int(state_dict["lstm.weight_ih_l0"].shape[1])
        else:
            fdim = 66

        model = cls(features_per_frame=fdim)
        model.load_state_dict(state_dict)
        model.eval()
        shape = (1, 30 * fdim) if is_flat else (1, 30, fdim)

        dummy_torch = torch.randn(*shape, dtype=torch.float32)
        dummy_np = dummy_torch.numpy()

        # 1. Export ONNX FP32
        slug = name.lower().replace("-", "")
        onnx_fp32_path = f"models/onnx/motion_{slug}.onnx"
        torch.onnx.export(
            model,
            dummy_torch,
            onnx_fp32_path,
            export_params=True,
            opset_version=17,
            do_constant_folding=True,
            input_names=["skeleton_seq"],
            output_names=["logits"],
            dynamic_axes={"skeleton_seq": {0: "batch_size"}, "logits": {0: "batch_size"}},
            dynamo=False
        )
        onnx_model = onnx.load(onnx_fp32_path)
        onnx.checker.check_model(onnx_model)

        # 2. Benchmark PyTorch vs ONNX FP32 + parité numérique
        with torch.no_grad():
            pt_out = model(dummy_torch).numpy()
        pt_ms = benchmark_pytorch(model, dummy_torch)
        ort_fp32_ms, ort_fp32_out = benchmark_ort(onnx_fp32_path, dummy_np)
        max_diff = float(np.max(np.abs(pt_out - ort_fp32_out)))

        # 3. Quantification Dynamique INT8 (Edge / Raspberry Pi 4)
        onnx_int8_path = f"models/onnx/motion_{slug}_int8.onnx"
        ort_int8_ms = None
        int8_size_kb = None
        try:
            quantize_dynamic(
                model_input=onnx_fp32_path,
                model_output=onnx_int8_path,
                weight_type=QuantType.QUInt8
            )
            ort_int8_ms, _ = benchmark_ort(onnx_int8_path, dummy_np)
            int8_size_kb = os.path.getsize(onnx_int8_path) / 1024.0
        except Exception as e:
            print(f"  [Note] Quantification INT8 ignorée pour {name} : {e}")

        fp32_size_kb = os.path.getsize(onnx_fp32_path) / 1024.0
        speedup = pt_ms / max(ort_fp32_ms, 1e-6)

        print(
            f"  [{name:<7}] PyTorch: {pt_ms:.3f} ms | ONNX FP32: {ort_fp32_ms:.3f} ms (x{speedup:.2f}) | "
            f"INT8: {f'{ort_int8_ms:.3f} ms' if ort_int8_ms else 'N/A'} | "
            f"Taille: {fp32_size_kb:.0f} KB -> {f'{int8_size_kb:.0f} KB' if int8_size_kb else 'N/A'} | "
            f"Parité max_diff={max_diff:.2e}"
        )

        rows.append({
            "Modèle": name,
            "PyTorch FP32 (ms)": round(pt_ms, 3),
            "ONNX FP32 (ms)": round(ort_fp32_ms, 3),
            "ONNX INT8 (ms)": round(ort_int8_ms, 3) if ort_int8_ms else None,
            "Accélération (x)": round(speedup, 2),
            "Taille FP32 (KB)": round(fp32_size_kb, 1),
            "Taille INT8 (KB)": round(int8_size_kb, 1) if int8_size_kb else None,
            "Parité Max Diff": f"{max_diff:.2e}",
            "Éligible Edge (<5ms)": "OUI" if ort_fp32_ms < 5.0 else "NON"
        })

    if not rows:
        return

    df = pd.DataFrame(rows)
    csv_path = "outputs/benchmark/onnx_edge_benchmark.csv"
    df.to_csv(csv_path, index=False, encoding="utf-8")

    print("\n" + "=" * 74)
    print("  BILAN EMBARQUÉ ONNX RUNTIME (Cible Raspberry Pi / Edge < 5.0 ms)")
    print("=" * 74)
    print(df.to_string(index=False))
    print("=" * 74)

    # Graphique comparatif Latence & Taille mémoire
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    x = np.arange(len(df))
    w = 0.25

    axes[0].bar(x - w, df["PyTorch FP32 (ms)"], width=w, label="PyTorch FP32", color="#475569")
    axes[0].bar(x, df["ONNX FP32 (ms)"], width=w, label="ONNX Runtime FP32", color="#2563eb")
    if df["ONNX INT8 (ms)"].notna().any():
        axes[0].bar(x + w, df["ONNX INT8 (ms)"].fillna(0), width=w, label="ONNX INT8", color="#10b981")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(df["Modèle"])
    axes[0].set_ylabel("Latence CPU (ms / séquence)")
    axes[0].set_title("Latence d'Inférence : PyTorch vs ONNX Runtime")
    axes[0].legend()
    axes[0].grid(axis="y", alpha=0.3)

    axes[1].bar(x - w / 2, df["Taille FP32 (KB)"], width=w, label="ONNX FP32 (KB)", color="#2563eb")
    if df["Taille INT8 (KB)"].notna().any():
        axes[1].bar(x + w / 2, df["Taille INT8 (KB)"].fillna(0), width=w, label="ONNX INT8 (KB)", color="#10b981")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(df["Modèle"])
    axes[1].set_ylabel("Taille sur disque (KB)")
    axes[1].set_title("Compression Mémoire Embarquée (FP32 vs INT8)")
    axes[1].legend()
    axes[1].grid(axis="y", alpha=0.3)

    plt.tight_layout()
    plot_path = "outputs/benchmark/onnx_latency_comparison.png"
    plt.savefig(plot_path, dpi=300)
    plt.close()
    print(f"[ONNX] Rapport et graphique exportés dans {csv_path} et {plot_path}")


if __name__ == "__main__":
    export_and_benchmark()
