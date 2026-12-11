"""
Tableau de Bord Web Interactif (app.py) - ISTIC Borj Cédria GLSI3 Projet 2
Centre de contrôle SOC pour la sécurisation passive de zones restreintes.

Lancement :
    streamlit run app.py
"""

import os
import json
import time
import tempfile
import cv2
import numpy as np
import pandas as pd
import streamlit as st

from src.pipeline import SurveillancePipeline, sanitize_fps
from src.zone_manager import ZoneManager
from src.alert_manager import AlertManager
from src.pose_detector import PoseDetector
from src.zone_editor_ui import render_interactive_zone_editor


# ==============================================================================
# Configuration de la page & Style SOC
# ==============================================================================
st.set_page_config(
    page_title="ISTIC Security Vision — Centre de Contrôle",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown(
    """
    <style>
        .block-container { padding-top: 1.5rem; padding-bottom: 1.5rem; }
        .metric-card {
            background: linear-gradient(135deg, #0f172a 0%, #1e293b 100%);
            border: 1px solid #334155;
            border-radius: 10px;
            padding: 14px 18px;
            color: #f8fafc;
        }
        .status-safe {
            background-color: #064e3b;
            border: 1px solid #10b981;
            color: #ecfdf5;
            padding: 10px 14px;
            border-radius: 8px;
            font-weight: 600;
            text-align: center;
        }
        .status-alert {
            background-color: #7f1d1d;
            border: 1px solid #ef4444;
            color: #fef2f2;
            padding: 10px 14px;
            border-radius: 8px;
            font-weight: 700;
            text-align: center;
        }
    </style>
    """,
    unsafe_allow_html=True
)


def init_session_state():
    if "running" not in st.session_state:
        st.session_state["running"] = False
    if "live_alerts" not in st.session_state:
        st.session_state["live_alerts"] = []
    if "uploaded_video_path" not in st.session_state:
        st.session_state["uploaded_video_path"] = None
    if "zone_preview_cache" not in st.session_state:
        st.session_state["zone_preview_cache"] = {}
    if "zone_preview_nonce" not in st.session_state:
        st.session_state["zone_preview_nonce"] = 0


init_session_state()


def get_preview_frame(video_source, frame_pct: float = 0.15) -> np.ndarray:
    """
    Capture une image nette d'aperçu pour l'éditeur visuel de zone.
    - Sur webcam : lit quelques frames de chauffe pour stabiliser l'auto-exposition.
    - Sur vidéo : se positionne à `frame_pct` de la durée pour montrer la scène active.
    """
    cap = cv2.VideoCapture(video_source)
    if not cap.isOpened():
        return np.zeros((480, 640, 3), dtype=np.uint8)

    frame = None
    try:
        if isinstance(video_source, int):
            for _ in range(5):
                ret, f = cap.read()
                if ret:
                    frame = f
        else:
            total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            if total > 5:
                target_idx = int(np.clip(frame_pct, 0.0, 0.98) * (total - 1))
                cap.set(cv2.CAP_PROP_POS_FRAMES, target_idx)
            ret, f = cap.read()
            if ret:
                frame = f
            else:
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                ret, f = cap.read()
                if ret:
                    frame = f
    finally:
        cap.release()

    if frame is not None:
        return frame
    return np.zeros((480, 640, 3), dtype=np.uint8)


def get_zone_preview_bundle(video_source, frame_pct: float = 0.15, force_refresh: bool = False) -> dict:
    """
    Met en cache l'image d'aperçu ainsi que le squelette et les réticules détectés
    afin d'éviter de rouvrir la webcam à chaque clic dans l'interface.
    """
    cache_key = (str(video_source), round(float(frame_pct), 2), st.session_state["zone_preview_nonce"])
    cache = st.session_state["zone_preview_cache"]
    if not force_refresh and cache_key in cache:
        return cache[cache_key]

    raw_frame = get_preview_frame(video_source, frame_pct=frame_pct)
    annotated = raw_frame.copy()
    reticles = []
    try:
        detector = PoseDetector(running_mode="image", num_poses=3)
        poses = detector.detect(raw_frame)
        for p_pose in poses:
            pt, pt_src, _ = detector.get_tracking_point(p_pose, raw_frame.shape)
            detector.draw_skeleton(annotated, p_pose, color=(0, 220, 140))
            reticles.append({"x": int(pt[0]), "y": int(pt[1]), "label": pt_src})
    except Exception:
        pass

    bundle = {"frame": annotated, "reticles": reticles}
    cache.clear()
    cache[cache_key] = bundle
    return bundle


# ==============================================================================
# En-tête
# ==============================================================================
st.title("🛡️ Sécurisation Passive de Zones Restreintes — Centre de Contrôle")
st.caption(
    "ISTIC Borj Cédria · GLSI3 · Privacy by Design (Loi n° 2004-63) : "
    "analyse cinématique squelettique MediaPipe + Multi-Tracking + Deep Learning PyTorch"
)

# ==============================================================================
# Barre latérale (Paramètres & Contrôles)
# ==============================================================================
with st.sidebar:
    st.header("⚙️ Configuration Système")

    source_mode = st.radio(
        "Source vidéo",
        ["Vidéo de test locale", "Importer un fichier vidéo", "Webcam en direct"]
    )

    video_source = "data/test_samples/person_walking.mp4"
    if source_mode == "Vidéo de test locale":
        sample_files = []
        for folder in ["data/test_samples", "data/raw_videos"]:
            if os.path.exists(folder):
                for f in os.listdir(folder):
                    if f.lower().endswith((".mp4", ".avi", ".mov", ".mkv")):
                        sample_files.append(os.path.join(folder, f))
        if sample_files:
            video_source = st.selectbox("Fichier disponible", sample_files)
        else:
            video_source = st.text_input("Chemin vidéo", value="data/test_samples/person_walking.mp4")

    elif source_mode == "Importer un fichier vidéo":
        uploaded = st.file_uploader("Choisir une vidéo (.mp4, .avi)", type=["mp4", "avi", "mov"])
        if uploaded is not None:
            tmp_dir = tempfile.gettempdir()
            tmp_path = os.path.join(tmp_dir, f"istic_upload_{uploaded.name}")
            with open(tmp_path, "wb") as f:
                f.write(uploaded.read())
            st.session_state["uploaded_video_path"] = tmp_path
            video_source = tmp_path
        elif st.session_state["uploaded_video_path"]:
            video_source = st.session_state["uploaded_video_path"]

    else:
        cam_idx = st.number_input("Index Webcam", min_value=0, max_value=5, value=0, step=1)
        video_source = int(cam_idx)

    st.divider()
    st.subheader("🧠 IA & Suivi Multi-Personnes")
    model_choice = st.selectbox(
        "Modèle de classification",
        options=["mlp", "cnn1d", "lstm"],
        format_func=lambda x: {"mlp": "MotionMLP (Base)", "cnn1d": "Motion1DCNN (Rapide)", "lstm": "MotionBi-LSTM (Séquentiel)"}[x]
    )
    num_poses = st.slider("Max personnes suivies", min_value=1, max_value=5, value=3)

    st.divider()
    st.subheader("📏 Seuils Cinématiques & Alertes")
    px_per_m = st.slider("Calibration (pixels / mètre)", min_value=40, max_value=300, value=120, step=10)
    run_speed = st.slider("Seuil Course (m/s)", min_value=1.0, max_value=4.0, value=2.0, step=0.1)
    loiter_time = st.slider("Stationnement prolongé (s)", min_value=2.0, max_value=30.0, value=6.0, step=1.0)
    fall_angle = st.slider("Angle de chute tronc (°)", min_value=35, max_value=80, value=55, step=5)
    enable_sound = st.checkbox("🔊 Alarme sonore lors d'alerte", value=True)
    if st.button("🔔 Tester le son d'alarme", width="stretch"):
        AlertManager.play_test_beep()
        st.audio(AlertManager.get_alarm_wav_bytes(), format="audio/wav", autoplay=True)
        st.toast("🔊 Alarme sonore 880/1175 Hz déclenchée !")

    st.divider()
    st.subheader("🎨 Calques Visuels (HUD)")
    show_skeleton = st.checkbox("Squelette (hors visage)", value=True)
    show_reticle = st.checkbox("Réticule adaptatif (Hanches / Torse)", value=True)
    show_zones = st.checkbox("Zones restreintes", value=True)
    show_boxes = st.checkbox("Boîtes & Labels", value=True)
    show_traj = st.checkbox("Trajectoires", value=True)
    show_radar = st.checkbox("Radar 2D Sol (Homographie)", value=True)


# ==============================================================================
# Onglets Principaux
# ==============================================================================
tab_live, tab_zone, tab_analytics, tab_benchmark = st.tabs([
    "🎥 Surveillance Live",
    "📐 Éditeur de Zone",
    "📊 Analytique, Heatmap & Export",
    "🧠 Benchmark IA (MLP vs CNN vs LSTM)"
])


# ------------------------------------------------------------------------------
# ONGLET 1 : SURVEILLANCE LIVE
# ------------------------------------------------------------------------------
with tab_live:
    ctrl_col1, ctrl_col2, ctrl_col3 = st.columns([1, 1, 4])
    with ctrl_col1:
        if st.button("▶ Démarrer", type="primary", width="stretch"):
            st.session_state["running"] = True
    with ctrl_col2:
        if st.button("⏹ Arrêter", width="stretch"):
            st.session_state["running"] = False

    # KPIs en haut
    kpi1, kpi2, kpi3, kpi4 = st.columns(4)
    kpi_fps = kpi1.empty()
    kpi_people = kpi2.empty()
    kpi_status = kpi3.empty()
    kpi_alerts_cnt = kpi4.empty()

    kpi_fps.metric("Performance (FPS)", "—")
    kpi_people.metric("Personnes suivies", "0")
    kpi_status.markdown('<div class="status-safe">EN ATTENTE</div>', unsafe_allow_html=True)
    kpi_alerts_cnt.metric("Snapshots capturés", str(len(AlertManager.list_saved_snapshots())))

    col_video, col_panel = st.columns([2.2, 1.0])
    with col_video:
        frame_placeholder = st.empty()
        tracks_table_placeholder = st.empty()
        if not st.session_state["running"]:
            if os.path.exists("outputs/annotated_output.mp4"):
                st.info("Cliquez sur **▶ Démarrer** pour lancer l'analyse en direct, ou consultez la dernière vidéo dans l'onglet Analytique.")
            else:
                st.info("Cliquez sur **▶ Démarrer** pour lancer la surveillance sur la source sélectionnée.")

    with col_panel:
        st.subheader("🚨 Panneau d'Alertes & Preuves")
        web_audio_placeholder = st.empty()
        alert_feed_placeholder = st.empty()
        snapshot_gallery_placeholder = st.empty()

        # Affichage initial des snapshots existants
        existing_snaps = AlertManager.list_saved_snapshots(limit=4)
        if existing_snaps and not st.session_state["running"]:
            with snapshot_gallery_placeholder.container():
                st.caption("Derniers snapshots enregistrés (`outputs/alerts/`) :")
                for sp in existing_snaps:
                    st.image(sp, caption=os.path.basename(sp), width="stretch")

    # Boucle de traitement vidéo temps réel
    if st.session_state["running"]:
        cap = cv2.VideoCapture(video_source)
        if not cap.isOpened():
            st.error(f"Impossible d'ouvrir la source vidéo : `{video_source}`.")
            st.session_state["running"] = False
        else:
            fps_src = sanitize_fps(cap.get(cv2.CAP_PROP_FPS), default_fps=25.0)
            w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

            pipeline = SurveillancePipeline(
                frame_shape=(h, w),
                fps=fps_src,
                num_poses=num_poses,
                model_type=model_choice,
                config_zone="configs/zones.json",
                pixels_per_meter=px_per_m,
                running_speed_m_s=run_speed,
                loitering_time_s=loiter_time,
                fall_angle_deg=fall_angle,
                min_hits=1,
                enable_sound=enable_sound,
                overwrite_log=True
            )

            os.makedirs("outputs", exist_ok=True)
            out_path = "outputs/annotated_output.mp4"
            is_live_webcam = isinstance(video_source, int)
            # Downscale large frames (>480px wide) for maximum MediaPipe CPU speed
            if w > 480:
                scale_disp = 480.0 / float(w)
                w, h = 480, int(round(h * scale_disp))
            else:
                scale_disp = 1.0

            frame_step = max(1, int(round(fps_src / 25.0))) if (not is_live_webcam and fps_src > 30.0) else 1
            writer_fps = fps_src / frame_step
            writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), writer_fps, (w, h))

            frame_idx = 0
            processed_idx = 0
            t_start = time.time()
            last_frame = None

            try:
                while cap.isOpened() and st.session_state["running"]:
                    ret, frame = cap.read()
                    if not ret:
                        break

                    frame_idx += 1
                    if frame_step > 1 and (frame_idx % frame_step) != 1:
                        continue

                    if scale_disp < 1.0:
                        frame = cv2.resize(frame, (w, h), interpolation=cv2.INTER_AREA)

                    processed_idx += 1
                    last_frame = frame.copy()
                    elapsed_s = max(time.time() - t_start, 1e-3)
                    timestamp_s = elapsed_s if is_live_webcam else (frame_idx / fps_src)
                    live_fps = processed_idx / elapsed_s

                    annotated, telemetry = pipeline.process_frame(
                        frame=frame,
                        frame_idx=frame_idx,
                        timestamp_s=timestamp_s,
                        measured_fps=live_fps,
                        show_skeleton=show_skeleton,
                        show_reticle=show_reticle,
                        show_zones=show_zones,
                        show_boxes=show_boxes,
                        show_trajectories=show_traj,
                        show_radar=show_radar
                    )
                    writer.write(annotated)

                    # Throttle Streamlit UI updates (every 3 processed frames) to avoid WebSocket bottleneck
                    if processed_idx % 3 == 1:
                        rgb_disp = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
                        frame_placeholder.image(rgb_disp, channels="RGB", width="stretch")

                        # Mise à jour KPIs
                        kpi_fps.metric("Performance (FPS)", f"{live_fps:.1f} FPS")
                        kpi_people.metric("Personnes suivies", str(telemetry["person_count"]))
                        if telemetry["alerts"]:
                            kpi_status.markdown(
                                f'<div class="status-alert">🚨 ALERTE : {telemetry["alerts"][0]}</div>',
                                unsafe_allow_html=True
                            )
                        else:
                            kpi_status.markdown('<div class="status-safe">✅ ZONE SÉCURISÉE</div>', unsafe_allow_html=True)

                        kpi_alerts_cnt.metric("Snapshots capturés", str(len(os.listdir("outputs/alerts")) if os.path.exists("outputs/alerts") else 0))

                        # Tableau des individus suivis
                        if telemetry["tracks"]:
                            df_tracks = pd.DataFrame(telemetry["tracks"])
                            df_tracks = df_tracks[["id", "status", "rule_movement", "fall_fsm", "ai_movement", "speed_m_s", "point_source"]]
                            df_tracks.columns = ["ID", "Statut", "Règles", "FSM Chute", f"IA ({model_choice.upper()})", "Vitesse (m/s)", "Point Suivi"]
                            tracks_table_placeholder.dataframe(df_tracks, width="stretch", hide_index=True)

                        # Mise à jour panneau d'alertes & snapshots
                        if pipeline.alert_manager.recent_alerts:
                            recent_df = pd.DataFrame([
                                {
                                    "Heure": a["time_wall"],
                                    "ID": f"#{a['person_id']}",
                                    "Alerte": ", ".join(a["alerts"]),
                                    "Vitesse": f"{a['speed_m_s']} m/s"
                                }
                                for a in pipeline.alert_manager.recent_alerts[:6]
                            ])
                            alert_feed_placeholder.dataframe(recent_df, width="stretch", hide_index=True)

                    snaps_all = AlertManager.list_saved_snapshots(limit=4) if telemetry["new_snapshots"] else []
                    if telemetry["new_snapshots"] and snaps_all:
                        if enable_sound:
                            import base64
                            b64_audio = base64.b64encode(AlertManager.get_alarm_wav_bytes()).decode("utf-8")
                            web_audio_placeholder.markdown(
                                f'<audio autoplay="true" style="display:none;"><source src="data:audio/wav;base64,{b64_audio}" type="audio/wav"></audio>',
                                unsafe_allow_html=True,
                            )
                        with snapshot_gallery_placeholder.container():
                            st.caption("Derniers snapshots capturés :")
                            for sp in snaps_all[:3]:
                                st.image(sp, caption=os.path.basename(sp), width="stretch")

            finally:
                cap.release()
                writer.release()
                st.session_state["running"] = False
                if last_frame is not None:
                    heatmap_ov = pipeline.heatmap_gen.generate_heatmap_overlay(last_frame)
                    cv2.imwrite("outputs/heatmaps/heatmap_overlay.png", heatmap_ov)
                    pipeline.heatmap_gen.save_plot("outputs/heatmaps/final_heatmap.png")
                st.success(f"Analyse terminée ({frame_idx} frames). Carte de chaleur et logs mis à jour.")


# ------------------------------------------------------------------------------
# ONGLET 2 : ÉDITEUR VISUEL DE ZONE (DRAG & DROP INTERACTIF)
# ------------------------------------------------------------------------------
with tab_zone:
    st.subheader("📐 Éditeur Visuel de Zones (Glisser-Déposer)")

    if st.session_state["running"]:
        st.info("⏸️ Arrêtez la surveillance en direct dans l'onglet 1 pour capturer une image et éditer les zones.")
    else:
        top_c1, top_c2, top_c3 = st.columns([1.4, 2.2, 2.4])
        with top_c1:
            if st.button("📸 Capturer une nouvelle image", width="stretch"):
                st.session_state["zone_preview_nonce"] += 1
        with top_c2:
            if isinstance(video_source, int):
                frame_pct = 0.0
                st.caption(f"📷 Source active : **Webcam #{video_source}** (auto-exposition stabilisée)")
            else:
                frame_pct = st.slider(
                    "Instant d'aperçu de la vidéo (%)",
                    min_value=0,
                    max_value=95,
                    value=15,
                    step=5,
                    label_visibility="collapsed",
                    help="Choisissez un instant où la personne est visible pour aligner facilement la zone."
                ) / 100.0
        with top_c3:
            st.caption("💡 **Astuce :** Glissez les coins, déplacez la zone entière, ou cliquez-glissez pour tracer un nouveau rectangle.")

        bundle = get_zone_preview_bundle(video_source, frame_pct=frame_pct)
        preview_frame = bundle["frame"]
        reticles = bundle["reticles"]
        ph, pw = preview_frame.shape[:2]

        zm = ZoneManager("configs/zones.json")
        scaled_zones = zm.get_scaled_zones(preview_frame.shape)
        if not scaled_zones:
            scaled_zones = [{
                "name": "Zone Restreinte",
                "is_restricted": True,
                "points": [
                    [int(pw * 0.22), int(ph * 0.16)],
                    [int(pw * 0.78), int(ph * 0.16)],
                    [int(pw * 0.78), int(ph * 0.90)],
                    [int(pw * 0.22), int(ph * 0.90)]
                ]
            }]

        editor_key = f"zone_editor_{abs(hash((str(video_source), round(frame_pct, 2), st.session_state['zone_preview_nonce']))) % 100000}"
        saved_payload = render_interactive_zone_editor(
            preview_bgr=preview_frame,
            zones=scaled_zones,
            reticles=reticles,
            key=editor_key
        )

        if saved_payload and saved_payload.get("zones"):
            ref_h = int(saved_payload.get("height", ph))
            ref_w = int(saved_payload.get("width", pw))
            zm_save = ZoneManager(config_path=None)
            for z_item in saved_payload["zones"]:
                pts = z_item.get("points", [])
                if len(pts) >= 3:
                    zm_save.add_zone(
                        name=str(z_item.get("name") or "Zone Restreinte").strip(),
                        polygon_points=[(int(p[0]), int(p[1])) for p in pts],
                        is_restricted=bool(z_item.get("is_restricted", True)),
                        frame_shape=(ref_h, ref_w)
                    )
            if zm_save.zones:
                zm_save.save_to_json("configs/zones.json")
                st.toast(f"✅ {len(zm_save.zones)} zone(s) enregistrée(s) dans configs/zones.json !")
                st.success(
                    f"💾 **{len(zm_save.zones)} zone(s) sauvegardée(s)** dans `configs/zones.json` "
                    f"(calibrées sur {ref_w}×{ref_h}, adaptation multi-résolution activée)."
                )

        with st.expander("📋 Voir le résumé JSON des zones enregistrées (`configs/zones.json`)"):
            zm_current = ZoneManager("configs/zones.json")
            st.json(zm_current.zones)


# ------------------------------------------------------------------------------
# ONGLET 3 : ANALYTIQUE, HEATMAP & EXPORT
# ------------------------------------------------------------------------------
with tab_analytics:
    st.subheader("📊 Rapport de Flux, Carte de Chaleur & Exports")

    log_file = "outputs/logs/events_log.csv"
    if os.path.exists(log_file):
        df_logs = pd.read_csv(log_file)
        if not df_logs.empty:
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Enregistrements", len(df_logs))
            intrusions_cnt = int((df_logs["status"] != "Autorisé").sum())
            c2.metric("Frames en Intrusion", intrusions_cnt)
            c3.metric("Vitesse Moyenne", f"{df_logs['speed_m_s'].mean():.2f} m/s")
            c4.metric("Vitesse Maximale", f"{df_logs['speed_m_s'].max():.2f} m/s")

            chart_c1, chart_c2 = st.columns(2)
            with chart_c1:
                st.caption("Évolution de la vitesse instantanée (m/s)")
                st.line_chart(df_logs[["timestamp_s", "speed_m_s"]].set_index("timestamp_s"))
            with chart_c2:
                st.caption("Répartition des états (Autorisé vs Intrusion)")
                st.bar_chart(df_logs["status"].value_counts())

            with st.expander("📋 Consulter le journal CSV brut"):
                st.dataframe(df_logs.tail(200), width="stretch")
        else:
            st.info("Le journal CSV est vide. Lancez une session de surveillance d'abord.")
    else:
        st.info("Aucun journal trouvé (`outputs/logs/events_log.csv`).")

    st.divider()
    hm_c1, hm_c2 = st.columns(2)
    with hm_c1:
        if os.path.exists("outputs/heatmaps/heatmap_overlay.png"):
            st.image("outputs/heatmaps/heatmap_overlay.png", caption="Heatmap superposée à la scène", width="stretch")
    with hm_c2:
        if os.path.exists("outputs/heatmaps/final_heatmap.png"):
            st.image("outputs/heatmaps/final_heatmap.png", caption="Carte de chaleur dense (Rapport)", width="stretch")

    st.divider()
    st.subheader("⬇️ Exports en 1 clic")
    dl1, dl2, dl3 = st.columns(3)
    with dl1:
        if os.path.exists(log_file):
            with open(log_file, "rb") as f:
                st.download_button("Télécharger Logs CSV", f, file_name="events_log.csv", mime="text/csv", width="stretch")
    with dl2:
        if os.path.exists("outputs/heatmaps/final_heatmap.png"):
            with open("outputs/heatmaps/final_heatmap.png", "rb") as f:
                st.download_button("Télécharger Heatmap PNG", f, file_name="final_heatmap.png", mime="image/png", width="stretch")
    with dl3:
        if os.path.exists("outputs/annotated_output.mp4"):
            with open("outputs/annotated_output.mp4", "rb") as f:
                st.download_button("Télécharger Vidéo MP4", f, file_name="annotated_output.mp4", mime="video/mp4", width="stretch")


# ------------------------------------------------------------------------------
# ONGLET 4 : BENCHMARK IA (MLP vs 1D-CNN vs Bi-LSTM)
# ------------------------------------------------------------------------------
with tab_benchmark:
    st.subheader("🧠 Comparaison Rigoureuse : MLP vs 1D-CNN vs Bi-LSTM")
    st.write(
        "Comparaison *from scratch* sur des séquences normalisées de 30 frames "
        "(centrées sur les hanches et mises à l'échelle par le tronc)."
    )

    bench_csv = "outputs/benchmark/benchmark_results.csv"
    if os.path.exists(bench_csv):
        df_bench = pd.read_csv(bench_csv)
        st.dataframe(df_bench, width="stretch", hide_index=True)

        bc1, bc2 = st.columns(2)
        with bc1:
            if os.path.exists("outputs/benchmark/benchmark_comparison.png"):
                st.image("outputs/benchmark/benchmark_comparison.png", caption="F1-Score, Latence CPU et Convergence", width="stretch")
        with bc2:
            if os.path.exists("outputs/benchmark/confusion_matrices.png"):
                st.image("outputs/benchmark/confusion_matrices.png", caption="Matrices de confusion comparées", width="stretch")
    else:
        st.warning("Aucun benchmark généré pour le moment. Exécutez `python train_benchmark.py`.")

    if st.button("🔄 Relancer le Benchmark Complet (MLP vs 1D-CNN vs Bi-LSTM)"):
        from train_benchmark import run_benchmark
        with st.spinner("Entraînement et évaluation des 3 architectures en cours..."):
            run_benchmark(epochs=20, batch_size=32)
        st.success("Benchmark terminé ! Actualisez la vue ou consultez les graphiques ci-dessus.")
        st.rerun()

    st.divider()
    st.subheader("⚡ Déploiement Embarqué : Export ONNX & Quantification INT8")
    onnx_csv = "outputs/benchmark/onnx_edge_benchmark.csv"
    if os.path.exists(onnx_csv):
        st.dataframe(pd.read_csv(onnx_csv), width="stretch", hide_index=True)
        if os.path.exists("outputs/benchmark/onnx_latency_comparison.png"):
            st.image("outputs/benchmark/onnx_latency_comparison.png", caption="PyTorch FP32 vs ONNX Runtime FP32 / INT8", width="stretch")
    else:
        st.info("Exécutez `python export_onnx.py` pour générer le benchmark ONNX embarqué.")
