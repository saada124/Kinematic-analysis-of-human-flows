"""
Module homography.py
Calibration spatiale par homographie planaire 3x3 (Inverse Perspective Mapping - IPM).
Permet :
- La projection des coordonnées image (pixels) vers un repère métrique réel au sol (mètres)
- Le calcul de vitesses physiques exactes indépendantes de la perspective de la caméra
- Le rendu d'une mini-carte radar 2D vue du ciel (Bird's-Eye View) incrustée sur la vidéo
"""

import json
import os
from typing import List, Tuple, Dict, Optional
import cv2
import numpy as np


class HomographyCalibrator:
    """
    Gère la transformation projective Image (px) -> Sol 2D (mètres) et le rendu Bird's-Eye View.
    """

    def __init__(self, config_path: Optional[str] = "configs/homography.json"):
        self.config_path = config_path
        self.src_points: Optional[np.ndarray] = None
        self.dst_points: Optional[np.ndarray] = None
        self.world_width_m: float = 5.0
        self.world_height_m: float = 4.0
        self.H: Optional[np.ndarray] = None

        if config_path and os.path.exists(config_path):
            self.load_from_json(config_path)

    def is_calibrated(self) -> bool:
        return self.H is not None

    def set_correspondences(
        self,
        image_points: List[List[float]],
        world_width_m: float = 5.0,
        world_height_m: float = 4.0
    ):
        """
        Calcule la matrice d'homographie H (3x3) à partir de 4 points au sol (ordre horaire :
        Haut-Gauche, Haut-Droit, Bas-Droit, Bas-Gauche) formant un rectangle réel de taille
        (world_width_m x world_height_m).
        """
        if len(image_points) != 4:
            raise ValueError("Exactement 4 points de correspondance sont requis pour l'homographie.")

        self.world_width_m = max(float(world_width_m), 0.5)
        self.world_height_m = max(float(world_height_m), 0.5)

        self.src_points = np.array(image_points, dtype=np.float32)
        self.dst_points = np.array([
            [0.0, 0.0],
            [self.world_width_m, 0.0],
            [self.world_width_m, self.world_height_m],
            [0.0, self.world_height_m]
        ], dtype=np.float32)

        self.H = cv2.getPerspectiveTransform(self.src_points, self.dst_points)

    def save_to_json(self, filepath: Optional[str] = None):
        target = filepath or self.config_path or "configs/homography.json"
        os.makedirs(os.path.dirname(target), exist_ok=True)
        payload = {
            "image_points": self.src_points.tolist() if self.src_points is not None else [],
            "world_width_m": self.world_width_m,
            "world_height_m": self.world_height_m
        }
        with open(target, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=4)
        print(f"[Homography] Calibration sauvegardée dans {target}")

    def load_from_json(self, filepath: str):
        with open(filepath, "r", encoding="utf-8") as f:
            data = json.load(f)
        pts = data.get("image_points", [])
        if len(pts) == 4:
            self.set_correspondences(
                image_points=pts,
                world_width_m=data.get("world_width_m", 5.0),
                world_height_m=data.get("world_height_m", 4.0)
            )
            print(f"[Homography] Matrice 3x3 chargée ({self.world_width_m}m x {self.world_height_m}m)")

    def image_to_world(self, point_px: Tuple[float, float]) -> Optional[Tuple[float, float]]:
        """Projette un point image (X, Y) en coordonnées métriques au sol (x_m, y_m)."""
        if self.H is None:
            return None
        vec = np.array([point_px[0], point_px[1], 1.0], dtype=np.float64)
        proj = self.H @ vec
        if abs(proj[2]) < 1e-6:
            return None
        return (float(proj[0] / proj[2]), float(proj[1] / proj[2]))

    def render_radar_minimap(
        self,
        tracks_world: List[Dict],
        zones_px: Optional[List[Dict]] = None,
        size: Tuple[int, int] = (180, 160)
    ) -> np.ndarray:
        """
        Génère une mini-carte 2D vue du ciel (Bird's-Eye View) avec grille métrique (1m),
        zones projetées et position en direct de chaque personne suivie.
        """
        mw, mh = size
        canvas = np.full((mh, mw, 3), (18, 22, 30), dtype=np.uint8)
        pad = 16
        usable_w = mw - 2 * pad
        usable_h = mh - 2 * pad

        def world_to_map(xm: float, ym: float) -> Tuple[int, int]:
            nx = np.clip(xm / self.world_width_m, -0.1, 1.1)
            ny = np.clip(ym / self.world_height_m, -0.1, 1.1)
            px = int(pad + nx * usable_w)
            py = int(pad + ny * usable_h)
            return px, py

        # Grille métrique 1m x 1m
        for gx in range(int(self.world_width_m) + 1):
            x_pix, _ = world_to_map(float(gx), 0.0)
            cv2.line(canvas, (x_pix, pad), (x_pix, mh - pad), (42, 50, 65), 1)
        for gy in range(int(self.world_height_m) + 1):
            _, y_pix = world_to_map(0.0, float(gy))
            cv2.line(canvas, (pad, y_pix), (mw - pad, y_pix), (42, 50, 65), 1)

        # Projection des zones restreintes sur le plan 2D
        if zones_px and self.H is not None:
            for z in zones_px:
                w_pts = []
                for p in z.get("points", []):
                    wp = self.image_to_world((p[0], p[1]))
                    if wp is not None:
                        w_pts.append(world_to_map(wp[0], wp[1]))
                if len(w_pts) >= 3:
                    arr = np.array(w_pts, dtype=np.int32).reshape((-1, 1, 2))
                    col = (0, 60, 180) if z.get("is_restricted", True) else (0, 120, 40)
                    cv2.fillPoly(canvas, [arr], col)
                    cv2.polylines(canvas, [arr], True, (0, 140, 255), 1, cv2.LINE_AA)

        # Affichage des personnes sur le radar
        for trk in tracks_world:
            wp = trk.get("world_pos")
            if wp is None:
                continue
            mx, my = world_to_map(wp[0], wp[1])
            dot_col = (0, 0, 255) if trk.get("is_intrusion") else (0, 255, 140)
            cv2.circle(canvas, (mx, my), 5, dot_col, -1, cv2.LINE_AA)
            cv2.circle(canvas, (mx, my), 8, dot_col, 1, cv2.LINE_AA)
            cv2.putText(canvas, f"#{trk['id']}", (mx + 7, my + 3),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.35, (230, 230, 230), 1, cv2.LINE_AA)

        # Cadre et titre
        cv2.rectangle(canvas, (0, 0), (mw - 1, mh - 1), (80, 100, 130), 1)
        cv2.putText(canvas, f"RADAR 2D ({self.world_width_m:.0f}x{self.world_height_m:.0f}m)", (6, 12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.35, (160, 210, 255), 1, cv2.LINE_AA)
        return canvas

    @staticmethod
    def overlay_minimap(frame: np.ndarray, minimap: np.ndarray, margin: int = 12):
        """Incruste la mini-carte Bird's-Eye View dans le coin inférieur droit."""
        fh, fw = frame.shape[:2]
        mh, mw = minimap.shape[:2]
        if mh + 2 * margin >= fh or mw + 2 * margin >= fw:
            return
        y1 = fh - mh - margin
        x1 = fw - mw - margin
        roi = frame[y1:y1 + mh, x1:x1 + mw]
        blended = cv2.addWeighted(minimap, 0.85, roi, 0.15, 0)
        frame[y1:y1 + mh, x1:x1 + mw] = blended

    @staticmethod
    def interactive_calibrate(
        video_source: any,
        world_width_m: float = 4.0,
        world_height_m: float = 3.0,
        output_json: str = "configs/homography.json"
    ):
        """Outil interactif OpenCV pour cliquer 4 points au sol et sauver configs/homography.json."""
        cap = cv2.VideoCapture(video_source)
        ret, frame = cap.read()
        cap.release()
        if not ret:
            print("[Homography] Impossible de lire la source vidéo.")
            return

        points = []
        labels = ["1: Haut-Gauche", "2: Haut-Droit", "3: Bas-Droit", "4: Bas-Gauche"]

        def on_mouse(event, x, y, flags, param):
            if event == cv2.EVENT_LBUTTONDOWN and len(points) < 4:
                points.append([x, y])

        win = "Calibration Homographie 4 Points - ISTIC Projet 2"
        cv2.namedWindow(win)
        cv2.setMouseCallback(win, on_mouse)

        while True:
            disp = frame.copy()
            for idx, pt in enumerate(points):
                cv2.circle(disp, tuple(pt), 6, (0, 255, 255), -1)
                cv2.putText(disp, labels[idx], (pt[0] + 8, pt[1] - 4),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1, cv2.LINE_AA)
            if len(points) >= 2:
                arr = np.array(points, dtype=np.int32).reshape((-1, 1, 2))
                cv2.polylines(disp, [arr], len(points) == 4, (0, 200, 255), 2)

            msg = (
                "4 points OK! Appuyez sur 's' pour sauvegarder."
                if len(points) == 4
                else f"Cliquez le point {labels[len(points)]} (r=reset, q=quitter)"
            )
            cv2.putText(disp, msg, (15, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (255, 255, 255), 2)
            cv2.imshow(win, disp)

            key = cv2.waitKey(20) & 0xFF
            if key == ord("q"):
                break
            elif key == ord("r"):
                points.clear()
            elif key == ord("s") and len(points) == 4:
                cal = HomographyCalibrator(config_path=None)
                cal.set_correspondences(points, world_width_m=world_width_m, world_height_m=world_height_m)
                cal.save_to_json(output_json)
                break

        cv2.destroyAllWindows()
