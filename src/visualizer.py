"""
Module visualizer.py
Rendu visuel, alertes dynamiques, journalisation CSV et carte de chaleur (WP6).
- Boîtes englobantes et étiquettes d'informations par personne (multi-personnes)
- Tracés de trajectoire lissée
- Bandeau d'alerte visuelle global (intrusion, course, chute, stationnement)
- Export de journal CSV des événements horodatés
- Génération de cartes de chaleur (Heatmaps) via Matplotlib et OpenCV
"""

import os
import csv
from typing import List, Tuple, Dict, Optional
import cv2
import numpy as np
import matplotlib.pyplot as plt


class CSVLogger:
    """
    Enregistreur horodaté des flux et incidents de sécurité au format CSV.
    """

    def __init__(self, log_path: str = "outputs/logs/events_log.csv", overwrite: bool = False):
        self.log_path = log_path
        os.makedirs(os.path.dirname(log_path), exist_ok=True)
        if overwrite or not os.path.exists(log_path):
            with open(log_path, "w", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                writer.writerow([
                    "timestamp_s", "frame_idx", "person_id", "status",
                    "movement_state", "speed_m_s", "zone", "alerts"
                ])

    def log_event(
        self,
        timestamp_s: float,
        frame_idx: int,
        person_id: int,
        status: str,
        movement_state: str,
        speed_m_s: float,
        zone: str,
        alerts: List[str]
    ):
        with open(self.log_path, "a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow([
                f"{timestamp_s:.2f}",
                frame_idx,
                person_id,
                status,
                movement_state,
                f"{speed_m_s:.2f}",
                zone or "Exterieur",
                " | ".join(alerts) if alerts else "RAS"
            ])


class HeatmapGenerator:
    """
    Accumulateur de trajectoires spatiales pour générer des cartes de chaleur (Heatmaps).
    """

    def __init__(self, frame_shape: Tuple[int, ...]):
        self.h, self.w = frame_shape[:2]
        self.accumulator = np.zeros((self.h, self.w), dtype=np.float32)

    def add_point(self, pt: Tuple[int, int], radius: int = 15):
        """Ajoute une zone de présence gaussienne autour d'un point (x, y)."""
        x, y = pt
        if 0 <= x < self.w and 0 <= y < self.h:
            cv2.circle(self.accumulator, (x, y), radius, 1.0, -1)

    def generate_heatmap_overlay(self, base_frame: np.ndarray, alpha: float = 0.5) -> np.ndarray:
        """Fusionne la carte de chaleur lissée avec l'image de fond."""
        if self.accumulator.max() <= 0:
            return base_frame.copy()
        blurred = cv2.GaussianBlur(self.accumulator, (45, 45), 0)
        norm = cv2.normalize(blurred, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)
        color_heatmap = cv2.applyColorMap(norm, cv2.COLORMAP_JET)

        mask = norm > 15
        if color_heatmap.shape[:2] != base_frame.shape[:2]:
            color_heatmap = cv2.resize(color_heatmap, (base_frame.shape[1], base_frame.shape[0]))
            mask = cv2.resize(mask.astype(np.uint8), (base_frame.shape[1], base_frame.shape[0])) > 0
        blended = base_frame.copy()
        blended[mask] = cv2.addWeighted(base_frame, 1 - alpha, color_heatmap, alpha, 0)[mask]
        return blended

    def save_plot(self, output_png: str = "outputs/heatmaps/final_heatmap.png"):
        """Sauvegarde la carte de chaleur sous forme de figure Matplotlib pour le rapport."""
        os.makedirs(os.path.dirname(output_png), exist_ok=True)
        plt.figure(figsize=(10, 6))
        blurred = cv2.GaussianBlur(self.accumulator, (35, 35), 0)
        plt.imshow(blurred, cmap="inferno", origin="upper")
        plt.colorbar(label="Intensité de présence / Fréquentation")
        plt.title("Carte de chaleur spatiale des trajectoires (Flux humains)")
        plt.axis("off")
        plt.tight_layout()
        plt.savefig(output_png, dpi=300)
        plt.close()
        print(f"[HeatmapGenerator] Carte de chaleur sauvegardée dans {output_png}")


class Visualizer:
    """
    Module de rendu graphique multi-personnes et d'affichage des alertes sur le flux vidéo.
    """

    # Palette distincte pour différencier les trajectoires des personnes suivies
    TRACK_COLORS = [
        (0, 255, 127),
        (255, 191, 0),
        (255, 105, 180),
        (0, 215, 255),
        (147, 112, 219)
    ]

    @staticmethod
    def get_track_color(person_id: int) -> Tuple[int, int, int]:
        return Visualizer.TRACK_COLORS[(person_id - 1) % len(Visualizer.TRACK_COLORS)]

    @staticmethod
    def get_bounding_box(pose: List[Dict[str, float]], frame_shape: Tuple[int, ...]) -> Tuple[int, int, int, int]:
        """Calcule la boîte englobante (xmin, ymin, xmax, ymax) de la personne."""
        h, w = frame_shape[:2]
        xs = [int(lm["x"] * w) for lm in pose if lm.get("visibility", 1.0) > 0.3]
        ys = [int(lm["y"] * h) for lm in pose if lm.get("visibility", 1.0) > 0.3]
        if not xs or not ys:
            return 0, 0, 0, 0

        pad = 20
        xmin = max(min(xs) - pad, 0)
        xmax = min(max(xs) + pad, w - 1)
        ymin = max(min(ys) - pad, 0)
        ymax = min(max(ys) + pad, h - 1)
        return xmin, ymin, xmax, ymax

    @staticmethod
    def draw_trajectory(frame: np.ndarray, trajectory: List[Tuple[int, int]], color: Tuple[int, int, int]):
        """Trace la trajectoire récente lissée d'un individu."""
        if len(trajectory) < 2:
            return
        pts = trajectory[-35:]
        for i in range(1, len(pts)):
            thickness = max(1, int(np.sqrt(i / len(pts)) * 3))
            cv2.line(frame, pts[i - 1], pts[i], color, thickness, cv2.LINE_AA)

    @staticmethod
    def draw_person_box(
        frame: np.ndarray,
        bbox: Tuple[int, int, int, int],
        person_id: int,
        status: str,
        movement: str,
        speed_m_s: float,
        alerts: List[str]
    ):
        """Affiche la boîte englobante et l'étiquette d'état pour un individu."""
        xmin, ymin, xmax, ymax = bbox
        is_alert = (status != "Autorisé") or len(alerts) > 0
        box_color = (0, 0, 255) if is_alert else Visualizer.get_track_color(person_id)

        if xmax > xmin and ymax > ymin:
            cv2.rectangle(frame, (xmin, ymin), (xmax, ymax), box_color, 2)
            label_text = f"ID #{person_id} | {status} | {movement} | {speed_m_s:.2f} m/s"
            (tw, th), _ = cv2.getTextSize(label_text, cv2.FONT_HERSHEY_SIMPLEX, 0.44, 1)
            top_y = max(ymin - 22, 0)
            cv2.rectangle(frame, (xmin, top_y), (min(xmin + tw + 8, frame.shape[1] - 1), top_y + 20), box_color, -1)
            cv2.putText(frame, label_text, (xmin + 4, top_y + 14),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.44, (255, 255, 255), 1, cv2.LINE_AA)

    @staticmethod
    def draw_global_overlay(
        frame: np.ndarray,
        all_alerts: List[str],
        person_count: int,
        fps: float,
        entries: int = 0,
        exits: int = 0
    ):
        """Affiche le bandeau d'alerte global en haut et les statistiques système en bas."""
        if all_alerts:
            unique_alerts = list(dict.fromkeys(all_alerts))
            alert_str = " | ".join(unique_alerts[:3])
            cv2.rectangle(frame, (0, 0), (frame.shape[1], 38), (0, 0, 220), -1)
            cv2.putText(frame, f"ALERTE: {alert_str}", (16, 25),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.60, (255, 255, 255), 2, cv2.LINE_AA)

        # Barre d'état inférieure compacte
        status_bar = f"FPS: {fps:.1f} | Suivis: {person_count} | Entrees: {entries} / Sorties: {exits}"
        (tw, th), _ = cv2.getTextSize(status_bar, cv2.FONT_HERSHEY_SIMPLEX, 0.48, 1)
        y_base = frame.shape[0] - 12
        cv2.rectangle(frame, (10, y_base - th - 6), (18 + tw, y_base + 6), (20, 20, 20), -1)
        cv2.putText(frame, status_bar, (14, y_base),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1, cv2.LINE_AA)

    @staticmethod
    def draw_hud(
        frame: np.ndarray,
        bbox: Tuple[int, int, int, int],
        person_id: int,
        status: str,
        movement: str,
        speed_m_s: float,
        alerts: List[str],
        fps: float
    ):
        """Méthode de compatibilité mono-personne."""
        Visualizer.draw_person_box(frame, bbox, person_id, status, movement, speed_m_s, alerts)
        Visualizer.draw_global_overlay(frame, alerts, person_count=1 if bbox != (0, 0, 0, 0) else 0, fps=fps)
