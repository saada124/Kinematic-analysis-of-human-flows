"""
Module pipeline.py
Moteur unifié de traitement frame par frame utilisé par main.py (CLI) et app.py (Streamlit).
Assemble :
- Détection multi-poses MediaPipe en RunningMode.VIDEO (suivi temporel natif)
- Fallback adaptatif (Hanches -> Torse) & Réticule tactique
- Multi-Tracking Kalman 2D + Algorithme Hongrois + Confirmation (Tentative -> Confirmé)
- Homographie planaire 3x3 (Vraie vitesse métrique au sol + Radar 2D Bird's-Eye View)
- Détection dynamique de chute en 3 phases (FSM) + Modèles IA (MLP / 1D-CNN / Bi-LSTM)
- Capture automatique de snapshots d'alertes, logs CSV et cartes de chaleur
"""

import os
from typing import Dict, List, Optional, Tuple
import numpy as np
import torch

from src.pose_detector import PoseDetector
from src.zone_manager import ZoneManager
from src.homography import HomographyCalibrator
from src.tracker import MultiPersonTracker
from src.model import load_motion_model, IDX_TO_CLASS
from src.visualizer import Visualizer, CSVLogger, HeatmapGenerator
from src.alert_manager import AlertManager


def sanitize_fps(raw_fps: Optional[float], default_fps: float = 25.0) -> float:
    """
    Corrige les valeurs de FPS aberrantes renvoyées par certaines webcams USB
    sous Windows DirectShow (ex: 0.0, -1.0 ou 1000.0).
    """
    if raw_fps is None:
        return default_fps
    try:
        val = float(raw_fps)
    except (TypeError, ValueError):
        return default_fps
    if val < 5.0 or val > 120.0 or np.isnan(val) or np.isinf(val):
        return default_fps
    return val


class SurveillancePipeline:
    """
    Orchestrateur complet d'analyse vidéo pour la sécurisation passive.
    """

    def __init__(
        self,
        frame_shape: Tuple[int, int],
        fps: float = 25.0,
        num_poses: int = 5,
        model_type: str = "mlp",
        config_zone: str = "configs/zones.json",
        config_homography: Optional[str] = "configs/homography.json",
        log_path: str = "outputs/logs/events_log.csv",
        alerts_dir: str = "outputs/alerts",
        pixels_per_meter: float = 120.0,
        running_speed_m_s: float = 2.0,
        loitering_time_s: float = 6.0,
        fall_angle_deg: float = 55.0,
        min_hits: int = 1,
        enable_sound: bool = True,
        overwrite_log: bool = False
    ):
        self.fps = sanitize_fps(fps, default_fps=25.0)
        self.frame_shape = frame_shape
        self.model_type = model_type

        pose_model_path = (
            "models/pose_landmarker_lite.task"
            if os.path.exists("models/pose_landmarker_lite.task")
            else "models/pose_landmarker_full.task"
        )
        self.pose_detector = PoseDetector(
            model_path=pose_model_path,
            num_poses=num_poses,
            running_mode="video"
        )
        self.zone_manager = ZoneManager(config_path=config_zone)
        self.homography = HomographyCalibrator(config_path=config_homography)
        virtual_line = self.zone_manager.get_virtual_line(frame_shape)

        self.tracker = MultiPersonTracker(
            max_age=20,
            min_hits=min_hits,
            max_distance_px=150.0,
            fps=self.fps,
            pixels_per_meter=pixels_per_meter,
            running_speed_m_s=running_speed_m_s,
            loitering_time_s=loitering_time_s,
            fall_angle_deg=fall_angle_deg,
            virtual_line=virtual_line,
            seq_len=30
        )

        self.ai_model, self.requires_flatten = load_motion_model(model_type)
        self.csv_logger = CSVLogger(log_path=log_path, overwrite=overwrite_log)
        self.heatmap_gen = HeatmapGenerator(frame_shape=frame_shape)
        self.alert_manager = AlertManager(alerts_dir=alerts_dir, cooldown_s=3.0, enable_sound=enable_sound)

    def reload_model(self, model_type: str):
        if model_type != self.model_type:
            self.model_type = model_type
            self.ai_model, self.requires_flatten = load_motion_model(model_type)

    def process_frame(
        self,
        frame: np.ndarray,
        frame_idx: int,
        timestamp_s: float,
        measured_fps: Optional[float] = None,
        show_skeleton: bool = True,
        show_reticle: bool = True,
        show_zones: bool = True,
        show_boxes: bool = True,
        show_trajectories: bool = True,
        show_radar: bool = True
    ) -> Tuple[np.ndarray, Dict]:
        """
        Traite une frame BGR complète et retourne (frame_annotée, résumé_télémétrie).
        """
        annotated = frame.copy()
        timestamp_ms = int(round(timestamp_s * 1000.0))
        poses = self.pose_detector.detect(frame, timestamp_ms=timestamp_ms)

        detections = []
        for pose in poses:
            pt, pt_source, _ = self.pose_detector.get_tracking_point(pose, frame.shape)
            bbox = Visualizer.get_bounding_box(pose, frame.shape)
            detections.append({
                "pose": pose,
                "centroid": pt,
                "point_source": pt_source,
                "bbox": bbox
            })

        active_tracks = self.tracker.update(detections)

        global_intrusion = False
        all_alerts: List[str] = []
        track_summaries: List[Dict] = []
        tracks_world_for_radar: List[Dict] = []
        new_snapshots: List[str] = []
        pending_alerts_records = []

        for trk in active_tracks:
            zone_res = self.zone_manager.check_point(trk.centroid, frame_shape=frame.shape)
            status = zone_res["status"]
            is_intrusion = zone_res["is_intrusion"]
            active_zones = zone_res["active_zones"]
            if is_intrusion:
                global_intrusion = True

            # Projection homographique en coordonnées métriques réelles (sol 2D)
            world_pos_m = self.homography.image_to_world(trk.centroid) if self.homography.is_calibrated() else None
            tracks_world_for_radar.append({
                "id": trk.track_id,
                "world_pos": world_pos_m,
                "is_intrusion": is_intrusion
            })

            kin_data = trk.kinematics.update(trk.centroid, active_zones, world_pos_m=world_pos_m)
            speed_m_s = kin_data["speed_m_s"]

            evt_data = trk.event_detector.evaluate(trk.pose, frame.shape, kin_data, zone_res)
            rule_movement = evt_data["movement_state_rule"]
            fall_fsm = evt_data["fall_fsm_state"]
            alerts = evt_data["alerts"]
            all_alerts.extend(alerts)

            # Inférence du modèle IA sur fenêtre glissante de 30 frames + lissage temporel
            trk.seq_buffer.add(trk.pose, frame.shape)
            ai_movement = rule_movement
            ai_conf = 0.0
            if self.ai_model is not None and trk.seq_buffer.is_ready():
                include_kin = getattr(self.ai_model, "features_per_frame", 66) > 66
                inp = trk.seq_buffer.get_tensor(
                    flatten=self.requires_flatten,
                    include_kinematics=include_kin
                )
                with torch.no_grad():
                    logits = self.ai_model(inp)
                    probs = torch.softmax(logits, dim=1).squeeze(0).cpu().numpy()
                trk.prob_history.append(probs)
                avg_probs = np.mean(trk.prob_history, axis=0)
                pred_idx = int(np.argmax(avg_probs))
                ai_conf = float(avg_probs[pred_idx])
                ai_movement = IDX_TO_CLASS.get(pred_idx, rule_movement)

                # Fusion hybride IA + Physique (FSM chute + seuils de vitesse)
                if fall_fsm in ("IMPACT", "CHUTE_CONFIRMEE") or float(avg_probs[3]) >= 0.70:
                    fused_movement = "Chute"
                elif ai_conf >= 0.55:
                    fused_movement = ai_movement
                else:
                    fused_movement = rule_movement
            else:
                fused_movement = rule_movement

            display_movement = f"{fused_movement} | {self.model_type.upper()}: {ai_movement}"

            # Accumulation carte de chaleur & journal CSV
            self.heatmap_gen.add_point(trk.centroid, radius=18)
            self.csv_logger.log_event(
                timestamp_s=timestamp_s,
                frame_idx=frame_idx,
                person_id=trk.track_id,
                status=status,
                movement_state=f"Regle={rule_movement};FSM={fall_fsm};{self.model_type.upper()}={ai_movement}",
                speed_m_s=speed_m_s,
                zone=",".join(active_zones),
                alerts=alerts
            )

            # Rendu individuel
            track_color = Visualizer.get_track_color(trk.track_id)
            if show_trajectories:
                Visualizer.draw_trajectory(annotated, kin_data["trajectory"], track_color)
            if show_skeleton:
                self.pose_detector.draw_skeleton(annotated, trk.pose, color=track_color)
            if show_reticle:
                self.pose_detector.draw_tracking_reticle(
                    annotated, trk.centroid, source_label=trk.point_source, is_intrusion=is_intrusion
                )
            if show_boxes:
                Visualizer.draw_person_box(
                    annotated, trk.bbox, trk.track_id, status, display_movement, speed_m_s, alerts
                )

            if alerts:
                pending_alerts_records.append({
                    "person_id": trk.track_id,
                    "alerts": alerts,
                    "speed_m_s": speed_m_s,
                    "movement": ai_movement,
                    "zones": active_zones
                })

            track_summaries.append({
                "id": trk.track_id,
                "status": status,
                "rule_movement": rule_movement,
                "fall_fsm": fall_fsm,
                "ai_movement": ai_movement,
                "speed_m_s": round(speed_m_s, 2),
                "point_source": trk.point_source,
                "alerts": alerts
            })

        # Rendu des zones, du radar 2D Bird's-Eye View et du bandeau global
        if show_zones:
            self.zone_manager.draw_zones(annotated, is_intruded=global_intrusion)

        if show_radar and self.homography.is_calibrated():
            minimap = self.homography.render_radar_minimap(
                tracks_world=tracks_world_for_radar,
                zones_px=self.zone_manager.get_scaled_zones(frame.shape),
                size=(180, 155)
            )
            self.homography.overlay_minimap(annotated, minimap, margin=10)

        entries, exits = self.tracker.get_total_entries_exits()
        disp_fps = measured_fps if measured_fps is not None else self.fps
        Visualizer.draw_global_overlay(
            annotated, all_alerts, person_count=len(active_tracks),
            fps=disp_fps, entries=entries, exits=exits
        )

        # Capture automatique des snapshots d'alerte
        for rec in pending_alerts_records:
            snap_path = self.alert_manager.process_alerts(
                annotated_frame=annotated,
                person_id=rec["person_id"],
                alerts=rec["alerts"],
                speed_m_s=rec["speed_m_s"],
                movement_state=rec["movement"],
                zone_names=rec["zones"],
                timestamp_s=timestamp_s
            )
            if snap_path:
                new_snapshots.append(snap_path)

        telemetry = {
            "person_count": len(active_tracks),
            "is_intrusion": global_intrusion,
            "alerts": list(dict.fromkeys(all_alerts)),
            "tracks": track_summaries,
            "entries": entries,
            "exits": exits,
            "new_snapshots": new_snapshots
        }
        return annotated, telemetry
