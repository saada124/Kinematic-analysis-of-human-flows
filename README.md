# ISTIC Borj Cédria - GLSI3 - Mini Projet Data Science (2026-2027)
## Projet 2 : Analyse cinématique des flux humains pour la sécurisation passive de zones restreintes avec MediaPipe

### Description du projet
Ce projet implémente un système complet de sécurisation passive multi-personnes de zones sensibles (salles serveurs, laboratoires, ateliers).
Conformément à la réglementation sur la protection des données personnelles (Loi organique tunisienne n° 2004-63), le système repose sur le principe de **Privacy by Design** : il n'effectue aucune reconnaissance faciale et n'exploite que la cinématique des 33 repères articulaires extraits par **MediaPipe PoseLandmarker**.

---

### Fonctionnalités principales
1. **Détection de Pose & Fallback Adaptatif (WP1) :**
   * Extraction temps réel via MediaPipe PoseLandmarker (API Tasks, support multi-personnes).
   * Réticule tactique visuel sur le point suivi avec **fallback adaptatif** : utilise nominalement le centre des hanches (`Hanches`), et bascule automatiquement sur le haut du torse (`Torse (Bureau)`) si les hanches sont masquées (ex : test devant une webcam de bureau).
2. **Multi-Tracking d'Identités Persistantes (Kalman 2D) :**
   * Filtre de Kalman linéaire 2D (`[x, y, vx, vy]`) couplé à l'algorithme hongrois (`scipy.optimize.linear_sum_assignment`) et à l'IoU, avec confirmation `Tentative -> Confirmé` pour éliminer les faux positifs éphémères.
3. **Homographie 2D & Zones Restreintes (WP2) :**
   * Matrice projective $3 \times 3$ (`src/homography.py`) convertissant la perspective caméra en coordonnées métriques réelles au sol + mini-carte radar 2D (*Bird's-Eye View*).
   * Éditeur visuel intégré au dashboard Streamlit ou traceur interactif OpenCV à la souris (`configs/zones.json`).
4. **Analyse Cinématique & FSM Chute Dynamique (WP3 & WP4) :**
   * Trajectoire lissée, vitesse métrique exacte au sol ($m/s$), accélération, direction et temps de séjour par personne.
   * Machine à états finis en 3 phases (`DEBOUT -> CHUTE_LIBRE -> IMPACT -> CHUTE_CONFIRMEE`) éliminant les faux positifs (se baisser/ramasser un objet), et comptage entrées/sorties avec hystérésis anti-rebond.
5. **Benchmark Deep Learning & Export Embarqué ONNX (WP5 + Bonus) :**
   * Comparaison rigoureuse de 3 architectures PyTorch entraînées *from scratch* sur séquences de 30 frames normalisées : **MotionMLP**, **Motion1DCNN** et **MotionBi-LSTM**.
   * Exportation ONNX + quantification dynamique INT8 (`export_onnx.py`) et benchmark de latence ONNX Runtime pour déploiement embarqué (Raspberry Pi 4).
6. **Centre de Contrôle Streamlit, Snapshots & Bilan (WP6) :**
   * Tableau de bord Web interactif (`app.py`) avec flux vidéo direct, éditeur de zones, panneau d'alertes, analytique et exports en 1 clic.
   * Capture automatique de preuves visuelles horodatées dans `outputs/alerts/` lors de tout incident.

---

### Structure du dépôt
```
data-science/
├── app.py                         # Tableau de bord Web interactif (Streamlit SOC)
├── main.py                        # Pipeline CLI multi-personnes
├── train_mlp.py                   # Entraînement unitaire du MLP
├── train_benchmark.py             # Benchmark comparatif : MLP vs 1D-CNN vs Bi-LSTM
├── configs/
│   ├── zones.json                 # Coordonnées des zones de surveillance
│   └── test_zone.json             # Zone de test pour person_walking.mp4
├── models/
│   ├── pose_landmarker_full.task  # Modèle MediaPipe Tasks
│   └── checkpoints/               # Poids PyTorch (.pth) des 3 modèles
├── src/
│   ├── pose_detector.py           # Extracteur MediaPipe + réticule + fallback bureau
│   ├── tracker.py                 # Multi-Object Tracker (algorithme hongrois + IoU)
│   ├── zone_manager.py            # Polygones JSON & point-in-polygon
│   ├── kinematics.py              # Lissage & grandeurs cinématiques par personne
│   ├── event_detector.py          # Machine à états & règles heuristiques
│   ├── model.py                   # Architectures MotionMLP, Motion1DCNN, MotionLSTM
│   ├── dataset.py                 # Normalisation spatiale invariante & buffer 30 frames
│   ├── alert_manager.py           # Capture automatique de snapshots & historique
│   ├── visualizer.py              # HUD multi-personnes, CSV Logger & Heatmaps
│   └── pipeline.py                # Orchestrateur unifié (partagé CLI & Streamlit)
├── outputs/
│   ├── alerts/                    # Snapshots JPG horodatés des incidents
│   ├── benchmark/                 # Tableaux & graphiques comparatifs (MLP/CNN/LSTM)
│   ├── heatmaps/                  # Cartes de chaleur spatiales
│   └── logs/                      # Journal CSV des événements
└── requirements.txt
```

---

### Installation et Reproduction

1. **Activer l'environnement virtuel :**
   ```powershell
   .\venv\Scripts\Activate.ps1
   ```

2. **Lancer le Tableau de Bord Web Streamlit (Recommandé) :**
   ```powershell
   .\venv\Scripts\python.exe -m streamlit run app.py
   ```

3. **Lancer le Benchmark complet (MLP vs 1D-CNN vs Bi-LSTM) :**
   ```powershell
   .\venv\Scripts\python.exe train_benchmark.py
   ```

4. **Lancer la surveillance en ligne de commande (CLI) :**
   * *Sur vidéo de test :*
     ```powershell
     .\venv\Scripts\python.exe main.py --video data/test_samples/person_walking.mp4 --config-zone configs/test_zone.json --model lstm --num-poses 3
     ```
   * *Sur webcam en direct :*
     ```powershell
     .\venv\Scripts\python.exe main.py --webcam 0 --model mlp --num-poses 3
     ```
   * *Tracer une zone à la souris :*
     ```powershell
     .\venv\Scripts\python.exe main.py --webcam 0 --draw-zone
     ```
