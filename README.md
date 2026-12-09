# 🏃‍♂️ Kinematic Analysis of Human Flows

> **Privacy-first passive security for restricted zones — powered by MediaPipe Pose, 2D Kalman Tracking, Homography, and Edge-Ready Deep Learning.**

[![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)](https://www.python.org/)
[![MediaPipe](https://img.shields.io/badge/MediaPipe-PoseLandmarker-green.svg)](https://developers.google.com/mediapipe)
[![PyTorch](https://img.shields.io/badge/PyTorch-MLP%20%7C%201D--CNN%20%7C%20Bi--LSTM-orange.svg)](https://pytorch.org/)
[![ONNX](https://img.shields.io/badge/ONNX%20Runtime-INT8%20Edge%20Ready-blueviolet.svg)](https://onnxruntime.ai/)
[![Streamlit](https://img.shields.io/badge/Dashboard-Streamlit%20SOC-red.svg)](https://streamlit.io/)

**No facial recognition. No identity storage.**  
This system secures sensitive areas (server rooms, labs, workshops) using **only the 33-joint body kinematics** extracted by MediaPipe — designed from the ground up with **Privacy by Design** (compliant with Tunisian Organic Law No. 2004-63).

---

## 📸 Live Detection in Action

Watch how the system tracks skeletons, computes real-world speed, projects positions onto a **2D Bird's-Eye Radar**, and triggers instant intrusion alerts:

| Bi-LSTM + 2D Radar (`6x4m`) | Multi-ID Tracking (`ID #2`) | MLP Motion Classifier (`2.42 m/s`) |
| :---: | :---: | :---: |
| ![Intrusion LSTM Radar](assets/demo/intrusion_lstm_radar.jpg) | ![Tracking ID 2 Radar](assets/demo/tracking_id2_radar.jpg) | ![Intrusion MLP Alert](assets/demo/intrusion_mlp_alert.jpg) |
| *Skeleton + trajectory + live 2D radar* | *Persistent IDs entering restricted zone* | *Real-time speed & motion classification* |

---

## 🔥 Spatial Heatmaps

Where do people walk and linger the most? The pipeline automatically accumulates trajectories into **spatial frequency heatmaps**:

| Camera Overlay | Pure Spatial Intensity |
| :---: | :---: |
| ![Heatmap Overlay](outputs/heatmaps/heatmap_overlay.png) | ![Final Heatmap](outputs/heatmaps/final_heatmap.png) |

---

## 📊 Model Benchmark & Edge Performance

We trained and compared **3 PyTorch architectures** from scratch on normalized 30-frame pose sequences (`Immobile`, `Marche`, `Course`, `Chute`), then exported and quantized them to **ONNX INT8** for edge devices like Raspberry Pi 4.

### 🎯 PyTorch Benchmark Results

| Model | Accuracy | Macro F1 | CPU Latency | Parameters | Weight Size | ISTIC Target (`>= 85%`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **MotionMLP** | **100.0%** | **100.0%** | **0.363 ms** | 1,180,804 | 4,627.3 KB | ✅ VALIDÉ |
| **Motion1D-CNN** | **100.0%** | **100.0%** | 0.693 ms | **112,260** | **449.3 KB** | ✅ VALIDÉ |
| **MotionBi-LSTM** | **100.0%** | **100.0%** | 1.766 ms | 175,684 | 693.8 KB | ✅ VALIDÉ |

![Benchmark Comparison](outputs/benchmark/benchmark_comparison.png)

### 🧩 Confusion Matrices

![Confusion Matrices](outputs/benchmark/confusion_matrices.png)

### ⚡ ONNX Runtime & INT8 Edge Quantization

| Model | PyTorch FP32 | ONNX FP32 | ONNX INT8 | Speedup | INT8 Size | Max Parity Diff | Edge Ready (`< 5 ms`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **MLP** | 0.301 ms | 0.131 ms | **0.062 ms** | 2.31x | 1,174.8 KB | `3.81e-06` | ✅ OUI |
| **1D-CNN** | 0.443 ms | 0.160 ms | 0.223 ms | **2.76x** | **119.0 KB** | `9.54e-07` | ✅ OUI |
| **Bi-LSTM** | 1.282 ms | 0.615 ms | 0.292 ms | 2.08x | 190.3 KB | `9.54e-07` | ✅ OUI |

![ONNX Latency Comparison](outputs/benchmark/onnx_latency_comparison.png)

---

## ✨ What It Does (In Simple Terms)

1. **🦴 Pose Detection + Smart Fallback** — Extracts 33 body landmarks in real time. Uses hip center by default, and automatically falls back to upper torso if hips are hidden (e.g., sitting at a desk).
2. **🎯 Persistent Multi-Person Tracking** — 2D Kalman Filter (`[x, y, vx, vy]`) + Hungarian matching keeps track of everyone without flickering IDs.
3. **🗺️ 2D Homography & Radar** — Converts camera perspective into real-world floor coordinates (`m/s`) and draws a live 2D mini-map (`RADAR 2D`).
4. **🚨 Fall & Intrusion Detection** — A 3-phase Finite State Machine (`DEBOUT -> CHUTE_LIBRE -> IMPACT -> CHUTE_CONFIRMEE`) catches real falls while ignoring normal bending, plus anti-bounce zone entry/exit alerts.
5. **🖥️ Streamlit Control Center** — Live video feed, interactive zone editor, alert snapshot gallery, CSV logs, and one-click exports.

---

## 🚀 Quick Start

1. **Activate your virtual environment:**
   ```powershell
   .\venv\Scripts\Activate.ps1
   ```

2. **Launch the Streamlit Dashboard (Recommended):**
   ```powershell
   .\venv\Scripts\python.exe -m streamlit run app.py
   ```

3. **Or run the CLI pipeline directly:**
   ```powershell
   # Run on sample video
   .\venv\Scripts\python.exe main.py --video data/test_samples/person_walking.mp4 --config-zone configs/test_zone.json --model lstm --num-poses 3

   # Run on live webcam
   .\venv\Scripts\python.exe main.py --webcam 0 --model mlp --num-poses 3

   # Draw a restricted zone with your mouse
   .\venv\Scripts\python.exe main.py --webcam 0 --draw-zone
   ```

4. **Reproduce the Benchmarks & ONNX Export:**
   ```powershell
   .\venv\Scripts\python.exe train_benchmark.py
   .\venv\Scripts\python.exe export_onnx.py
   ```

---

## 📁 Project Structure

```text
├── app.py                   # Streamlit SOC web dashboard
├── main.py                  # Multi-person CLI pipeline
├── train_mlp.py             # Single MLP training script
├── train_benchmark.py       # MLP vs 1D-CNN vs Bi-LSTM benchmark
├── export_onnx.py           # ONNX export + INT8 quantization benchmark
├── configs/                 # Restricted zone polygons & homography matrix
├── models/                  # MediaPipe .task model & ONNX runtime weights
├── outputs/                 # Benchmark charts, confusion matrices & heatmaps
├── assets/demo/             # Live alert & 2D radar screenshots
└── src/
    ├── pose_detector.py     # MediaPipe extractor + torso fallback
    ├── tracker.py           # 2D Kalman + Hungarian multi-object tracker
    ├── homography.py        # 2D projective transform & bird's-eye radar
    ├── zone_manager.py      # JSON polygon zones & intrusion checks
    ├── zone_editor_ui.py    # Interactive zone editor UI
    ├── kinematics.py        # Trajectory smoothing & metric speed/accel
    ├── event_detector.py    # Fall FSM & zone entry/exit logic
    ├── dataset.py           # 30-frame normalized sequence buffer
    ├── model.py             # MotionMLP, Motion1DCNN, MotionLSTM
    ├── alert_manager.py     # Timestamped alert snapshot capture
    ├── visualizer.py        # HUD overlay, CSV logger & heatmaps
    └── pipeline.py          # Unified pipeline orchestrator
```

---

*ISTIC Borj Cédria — GLSI3 — Mini Projet Data Science (2026–2027)*
