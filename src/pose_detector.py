"""
Module pose_detector.py
Wrapper pour MediaPipe PoseLandmarker (API Tasks) conforme au cahier des charges ISTIC Projet 2.
Extrait les 33 points squelettiques en temps réel tout en respectant l'anonymisation des personnes.
Inclut le fallback adaptatif (Hanches -> Torse/Épaules pour webcam bureau) et le réticule visuel.
"""

import os
from typing import List, Dict, Tuple
import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision


class PoseDetector:
    """
    Détecteur de pose humaine basé sur MediaPipe PoseLandmarker.
    Prend en charge l'inférence multi-personnes en temps réel et extrait les 33 repères.
    """

    # Indices des repères anatomiques standards MediaPipe Pose
    LEFT_SHOULDER = 11
    RIGHT_SHOULDER = 12
    LEFT_ELBOW = 13
    RIGHT_ELBOW = 14
    LEFT_WRIST = 15
    RIGHT_WRIST = 16
    LEFT_HIP = 23
    RIGHT_HIP = 24
    LEFT_KNEE = 25
    RIGHT_KNEE = 26
    LEFT_ANKLE = 27
    RIGHT_ANKLE = 28

    # Connexions squelettiques pour le tracé (hors visage : 0..10 exclus)
    POSE_CONNECTIONS = [
        (11, 12), (11, 13), (13, 15), (12, 14), (14, 16),
        (11, 23), (12, 24), (23, 24),
        (23, 25), (24, 26), (25, 27), (26, 28),
        (27, 29), (28, 30), (29, 31), (30, 32), (27, 31), (28, 32)
    ]

    def __init__(
        self,
        model_path: str = "models/pose_landmarker_full.task",
        num_poses: int = 5,
        running_mode: str = "video"
    ):
        if not os.path.exists(model_path):
            raise FileNotFoundError(
                f"Modèle introuvable à l'emplacement '{model_path}'. "
                "Vérifiez le téléchargement du fichier pose_landmarker_full.task."
            )

        self.running_mode = running_mode.lower().strip()
        mp_mode = vision.RunningMode.VIDEO if self.running_mode == "video" else vision.RunningMode.IMAGE
        self._last_timestamp_ms = -1

        base_options = python.BaseOptions(model_asset_path=model_path)
        options = vision.PoseLandmarkerOptions(
            base_options=base_options,
            running_mode=mp_mode,
            output_segmentation_masks=False,
            num_poses=num_poses,
            min_pose_detection_confidence=0.5,
            min_pose_presence_confidence=0.5,
            min_tracking_confidence=0.5
        )
        self.detector = vision.PoseLandmarker.create_from_options(options)

    def detect(self, bgr_frame: np.ndarray, timestamp_ms: int = None) -> List[List[Dict[str, float]]]:
        """
        Détecte les poses sur une image BGR.
        En mode VIDEO, exploite le suivi temporel interne MediaPipe (detect_for_video)
        avec garantie de monotonie stricte des horodatages.
        """
        rgb_frame = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

        if self.running_mode == "video":
            if timestamp_ms is None:
                ts = self._last_timestamp_ms + 33 if self._last_timestamp_ms >= 0 else 0
            else:
                ts = int(timestamp_ms)
                if ts <= self._last_timestamp_ms:
                    ts = self._last_timestamp_ms + 1
            self._last_timestamp_ms = ts
            result = self.detector.detect_for_video(mp_image, ts)
        else:
            result = self.detector.detect(mp_image)

        poses_data = []
        if result.pose_landmarks:
            for pose_landmarks in result.pose_landmarks:
                pose_dict = []
                for lm in pose_landmarks:
                    pose_dict.append({
                        "x": lm.x,
                        "y": lm.y,
                        "z": lm.z,
                        "visibility": getattr(lm, "visibility", 1.0)
                    })
                poses_data.append(pose_dict)
        return poses_data

    @staticmethod
    def get_hip_center(pose: List[Dict[str, float]], frame_shape: Tuple[int, ...]) -> Tuple[int, int]:
        """
        Calcule le centre des hanches en coordonnées pixels (x, y).
        Point clé nominal pour le suivi cinématique et le test point-in-polygon.
        """
        h, w = frame_shape[:2]
        left_hip = pose[PoseDetector.LEFT_HIP]
        right_hip = pose[PoseDetector.RIGHT_HIP]

        cx = int(np.clip((left_hip["x"] + right_hip["x"]) / 2.0, 0.0, 1.0) * (w - 1))
        cy = int(np.clip((left_hip["y"] + right_hip["y"]) / 2.0, 0.0, 1.0) * (h - 1))
        return cx, cy

    @staticmethod
    def get_tracking_point(
        pose: List[Dict[str, float]],
        frame_shape: Tuple[int, ...],
        min_visibility: float = 0.45
    ) -> Tuple[Tuple[int, int], str, float]:
        """
        Sélectionne dynamiquement le meilleur point d'ancrage anatomique :
        1. Nominal : Centre des hanches (si visibles et dans le cadre [0, 0.96]).
        2. Fallback bureau / occlusion basse : Milieu du torse / épaules.
        3. Fallback ultime : Barycentre des points corporels visibles.

        Retourne : ((cx, cy), source_label, confidence)
        """
        h, w = frame_shape[:2]
        l_hip = pose[PoseDetector.LEFT_HIP]
        r_hip = pose[PoseDetector.RIGHT_HIP]

        hip_nx = (l_hip["x"] + r_hip["x"]) / 2.0
        hip_ny = (l_hip["y"] + r_hip["y"]) / 2.0
        hip_vis = min(l_hip.get("visibility", 0.0), r_hip.get("visibility", 0.0))

        # Vérifier que les hanches sont bien visibles et pas extrapolées hors du bas de l'image
        hips_in_frame = (0.02 <= hip_nx <= 0.98) and (0.02 <= hip_ny <= 0.96)
        if hip_vis >= min_visibility and hips_in_frame:
            cx = int(hip_nx * w)
            cy = int(hip_ny * h)
            return (cx, cy), "Hanches", float((l_hip["visibility"] + r_hip["visibility"]) / 2.0)

        # Fallback adaptatif : Épaules / haut du torse (idéal pour webcam assis à un bureau)
        l_sh = pose[PoseDetector.LEFT_SHOULDER]
        r_sh = pose[PoseDetector.RIGHT_SHOULDER]
        sh_vis = (l_sh.get("visibility", 0.0) + r_sh.get("visibility", 0.0)) / 2.0

        if sh_vis >= 0.3:
            sh_nx = (l_sh["x"] + r_sh["x"]) / 2.0
            sh_ny = (l_sh["y"] + r_sh["y"]) / 2.0
            sh_width_px = abs(l_sh["x"] - r_sh["x"]) * w

            cx = int(np.clip(sh_nx, 0.0, 1.0) * (w - 1))
            # Descendre légèrement sous la ligne des épaules vers le sternum
            cy = int(np.clip(sh_ny * h + 0.22 * sh_width_px, 0, h - 1))
            return (cx, cy), "Torse (Bureau)", float(sh_vis)

        # Fallback ultime sur tous les points corporels visibles (hors visage 0..10)
        visible_pts = [
            (lm["x"] * w, lm["y"] * h, lm.get("visibility", 0.0))
            for lm in pose[11:]
            if lm.get("visibility", 0.0) > 0.25 and 0.0 <= lm["x"] <= 1.0 and 0.0 <= lm["y"] <= 1.0
        ]
        if visible_pts:
            cx = int(np.clip(np.mean([p[0] for p in visible_pts]), 0, w - 1))
            cy = int(np.clip(np.mean([p[1] for p in visible_pts]), 0, h - 1))
            avg_vis = float(np.mean([p[2] for p in visible_pts]))
            return (cx, cy), "Corps (Partiel)", avg_vis

        return PoseDetector.get_hip_center(pose, frame_shape), "Hanches (Est.)", float(hip_vis)

    @staticmethod
    def get_torso_scale(pose: List[Dict[str, float]], frame_shape: Tuple[int, ...]) -> float:
        """
        Calcule la taille du tronc en pixels (distance moyenne épaules - hanches).
        Sert de facteur d'échelle pour normaliser les séquences du MLP.
        """
        h, w = frame_shape[:2]
        l_sh = np.array([pose[PoseDetector.LEFT_SHOULDER]["x"] * w, pose[PoseDetector.LEFT_SHOULDER]["y"] * h])
        r_sh = np.array([pose[PoseDetector.RIGHT_SHOULDER]["x"] * w, pose[PoseDetector.RIGHT_SHOULDER]["y"] * h])
        l_hip = np.array([pose[PoseDetector.LEFT_HIP]["x"] * w, pose[PoseDetector.LEFT_HIP]["y"] * h])
        r_hip = np.array([pose[PoseDetector.RIGHT_HIP]["x"] * w, pose[PoseDetector.RIGHT_HIP]["y"] * h])

        mid_shoulder = (l_sh + r_sh) / 2.0
        mid_hip = (l_hip + r_hip) / 2.0
        torso_len = np.linalg.norm(mid_shoulder - mid_hip)
        return max(float(torso_len), 1.0)

    @staticmethod
    def draw_skeleton(frame: np.ndarray, pose: List[Dict[str, float]], color: Tuple[int, int, int] = (0, 255, 0)):
        """
        Dessine le squelette et les articulations sur la frame BGR sans afficher le visage (respect vie privée).
        """
        h, w = frame.shape[:2]
        # On ne trace pas le visage (repères 0 à 10 exclus pour respecter la loi n° 2004-63)
        body_points = {}
        for idx in range(11, len(pose)):
            lm = pose[idx]
            if lm["visibility"] > 0.35:
                px, py = int(lm["x"] * w), int(lm["y"] * h)
                if 0 <= px < w and 0 <= py < h:
                    body_points[idx] = (px, py)
                    cv2.circle(frame, (px, py), 4, color, -1)

        # Tracé des os
        for p1, p2 in PoseDetector.POSE_CONNECTIONS:
            if p1 in body_points and p2 in body_points:
                cv2.line(frame, body_points[p1], body_points[p2], color, 2)

    @staticmethod
    def draw_tracking_reticle(
        frame: np.ndarray,
        point: Tuple[int, int],
        source_label: str = "Hanches",
        is_intrusion: bool = False
    ):
        """
        Dessine un réticule tactique haute visibilité autour du point suivi (Hanches ou Torse).
        """
        cx, cy = point
        if is_intrusion:
            color = (0, 0, 255)  # Rouge vif en intrusion
        elif "Hanches" in source_label:
            color = (0, 230, 255)  # Jaune or nominal
        else:
            color = (255, 210, 0)  # Cyan pour fallback Torse (Bureau)

        radius = 14
        tick = 7

        # Cercle extérieur + point central
        cv2.circle(frame, (cx, cy), radius, color, 2, cv2.LINE_AA)
        cv2.circle(frame, (cx, cy), 4, color, -1, cv2.LINE_AA)

        # Réticule en croix (4 branches)
        cv2.line(frame, (cx - radius - tick, cy), (cx - radius + 3, cy), color, 2, cv2.LINE_AA)
        cv2.line(frame, (cx + radius - 3, cy), (cx + radius + tick, cy), color, 2, cv2.LINE_AA)
        cv2.line(frame, (cx, cy - radius - tick), (cx, cy - radius + 3), color, 2, cv2.LINE_AA)
        cv2.line(frame, (cx, cy + radius - 3), (cx, cy + radius + tick), color, 2, cv2.LINE_AA)

        # Badge d'information compact
        badge_text = f"Point: {source_label}"
        (tw, th), _ = cv2.getTextSize(badge_text, cv2.FONT_HERSHEY_SIMPLEX, 0.42, 1)
        bx = min(cx + radius + 8, max(frame.shape[1] - tw - 10, 0))
        by = max(cy - 6, th + 6)
        cv2.rectangle(frame, (bx - 3, by - th - 4), (bx + tw + 4, by + 4), (20, 20, 20), -1)
        cv2.rectangle(frame, (bx - 3, by - th - 4), (bx + tw + 4, by + 4), color, 1)
        cv2.putText(frame, badge_text, (bx, by), cv2.FONT_HERSHEY_SIMPLEX, 0.42, color, 1, cv2.LINE_AA)
