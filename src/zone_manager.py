"""
Module zone_manager.py
Gestion des zones restreintes polygonales (WP2) avec adaptation multi-résolution automatique.
- Définition interactive à la souris ou via le tableau de bord Streamlit
- Persistance JSON hybride (coordonnées pixels + coordonnées normalisées [0,1] + résolution de référence)
- Redimensionnement proportionnel automatique lors du passage Vidéo <-> Webcam
- Dérivation automatique d'une ligne virtuelle de comptage (Entrées / Sorties)
- Test géométrique Point-in-Polygon (cv2.pointPolygonTest) et rendu HUD
"""

import json
import os
from typing import List, Tuple, Dict, Optional
import cv2
import numpy as np


class ZoneManager:
    """
    Gestionnaire des zones géométriques de surveillance (autorisées ou restreintes)
    avec prise en charge native du redimensionnement multi-résolution.
    """

    STANDARD_RESOLUTIONS = [
        (640, 480),
        (768, 432),
        (960, 540),
        (1280, 720),
        (1920, 1080)
    ]

    def __init__(self, config_path: Optional[str] = "configs/zones.json"):
        self.config_path = config_path
        self.zones: List[Dict] = []
        if config_path and os.path.exists(config_path):
            self.load_from_json(config_path)

    def add_zone(
        self,
        name: str,
        polygon_points: List[Tuple[int, int]],
        is_restricted: bool = True,
        frame_shape: Optional[Tuple[int, ...]] = None,
        virtual_line: Optional[List[List[int]]] = None
    ):
        """
        Ajoute une zone définie par une liste de sommets (x, y).
        Si frame_shape (h, w) est fourni, enregistre aussi les coordonnées normalisées [0, 1]
        pour garantir la portabilité entre vidéo HD et webcam.
        """
        pts_list = [[int(p[0]), int(p[1])] for p in polygon_points]
        zone_entry: Dict[str, any] = {
            "name": name,
            "points": pts_list,
            "is_restricted": is_restricted
        }
        if frame_shape is not None and len(frame_shape) >= 2:
            h, w = int(frame_shape[0]), int(frame_shape[1])
            if w > 0 and h > 0:
                zone_entry["ref_size"] = [w, h]
                zone_entry["normalized_points"] = [
                    [round(float(p[0]) / w, 5), round(float(p[1]) / h, 5)]
                    for p in pts_list
                ]
        if virtual_line is not None:
            zone_entry["virtual_line"] = virtual_line

        self.zones.append(zone_entry)

    def save_to_json(self, filepath: Optional[str] = None):
        """Sauvegarde les zones configurées dans un fichier JSON."""
        target_path = filepath or self.config_path or "configs/zones.json"
        os.makedirs(os.path.dirname(target_path), exist_ok=True)
        with open(target_path, "w", encoding="utf-8") as f:
            json.dump(self.zones, f, indent=4, ensure_ascii=False)
        print(f"[ZoneManager] Zones sauvegardées dans {target_path}")

    def load_from_json(self, filepath: str):
        """Charge les zones depuis un fichier JSON."""
        if not os.path.exists(filepath):
            print(f"[ZoneManager] Avertissement: fichier {filepath} non trouvé.")
            return
        with open(filepath, "r", encoding="utf-8") as f:
            self.zones = json.load(f)
        print(f"[ZoneManager] {len(self.zones)} zone(s) chargée(s) depuis {filepath}")

    @classmethod
    def get_scaled_points(
        cls,
        zone: Dict,
        frame_shape: Optional[Tuple[int, ...]] = None
    ) -> List[List[int]]:
        """
        Retourne les sommets du polygone adaptés à la résolution `frame_shape` (h, w).
        Préserve les coordonnées exactes si la résolution correspond à `ref_size`,
        et redimensionne proportionnellement si la source change (ex: Vidéo -> Webcam 640x480).
        """
        raw_pts = zone.get("points", [])
        if not raw_pts or frame_shape is None or len(frame_shape) < 2:
            return [[int(p[0]), int(p[1])] for p in raw_pts]

        h, w = int(frame_shape[0]), int(frame_shape[1])
        if w <= 0 or h <= 0:
            return [[int(p[0]), int(p[1])] for p in raw_pts]

        ref_size = zone.get("ref_size")
        if isinstance(ref_size, (list, tuple)) and len(ref_size) == 2:
            ref_w, ref_h = int(ref_size[0]), int(ref_size[1])
            if ref_w == w and ref_h == h:
                return [[int(p[0]), int(p[1])] for p in raw_pts]
            if ref_w > 0 and ref_h > 0:
                sx, sy = w / float(ref_w), h / float(ref_h)
                return [
                    [
                        int(np.clip(round(p[0] * sx), 0, w - 1)),
                        int(np.clip(round(p[1] * sy), 0, h - 1))
                    ]
                    for p in raw_pts
                ]

        norm_pts = zone.get("normalized_points")
        if isinstance(norm_pts, list) and len(norm_pts) == len(raw_pts):
            return [
                [
                    int(np.clip(round( float(np_pt[0]) * w ), 0, w - 1)),
                    int(np.clip(round( float(np_pt[1]) * h ), 0, h - 1))
                ]
                for np_pt in norm_pts
            ]

        # Fallback pour JSON legacy sans ref_size ni normalized_points :
        # Si des points débordent du cadre courant (ex: X=722 sur webcam 640x480),
        # on infère la résolution de référence et on met à l'échelle.
        max_x = max(p[0] for p in raw_pts)
        max_y = max(p[1] for p in raw_pts)
        if max_x >= w or max_y >= h:
            inferred_w, inferred_h = max(w, max_x + 20), max(h, max_y + 20)
            for std_w, std_h in cls.STANDARD_RESOLUTIONS:
                if std_w >= max_x and std_h >= max_y:
                    inferred_w, inferred_h = std_w, std_h
                    break
            sx, sy = w / float(inferred_w), h / float(inferred_h)
            return [
                [
                    int(np.clip(round(p[0] * sx), 0, w - 1)),
                    int(np.clip(round(p[1] * sy), 0, h - 1))
                ]
                for p in raw_pts
            ]

        return [[int(p[0]), int(p[1])] for p in raw_pts]

    def get_scaled_zones(self, frame_shape: Optional[Tuple[int, ...]] = None) -> List[Dict]:
        """Retourne une copie des zones avec leurs sommets mis à l'échelle pour `frame_shape`."""
        scaled = []
        for z in self.zones:
            z_copy = dict(z)
            z_copy["points"] = self.get_scaled_points(z, frame_shape)
            scaled.append(z_copy)
        return scaled

    def get_virtual_line(
        self,
        frame_shape: Optional[Tuple[int, ...]] = None
    ) -> Optional[Tuple[Tuple[int, int], Tuple[int, int]]]:
        """
        Retourne la ligne virtuelle de comptage ((x1, y1), (x2, y2)) adaptée à `frame_shape`.
        Si aucune ligne explicite n'est définie dans le JSON, dérive automatiquement la frontière
        d'entrée principale (bord gauche étendu) de la première zone restreinte.
        """
        if not self.zones:
            return None

        target_zone = next((z for z in self.zones if z.get("is_restricted", True)), self.zones[0])

        # Si une ligne virtuelle explicite est stockée dans la zone
        if "virtual_line" in target_zone and len(target_zone["virtual_line"]) == 2:
            vline_zone = {
                "points": target_zone["virtual_line"],
                "ref_size": target_zone.get("ref_size")
            }
            s_pts = self.get_scaled_points(vline_zone, frame_shape)
            return ((int(s_pts[0][0]), int(s_pts[0][1])), (int(s_pts[1][0]), int(s_pts[1][1])))

        pts = self.get_scaled_points(target_zone, frame_shape)
        if len(pts) < 3:
            return None

        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        x_edge = int(min(xs))
        y_min = int(min(ys))
        y_max = int(max(ys))

        if frame_shape is not None and len(frame_shape) >= 2:
            h = int(frame_shape[0])
            pad_y = int(max(20, (y_max - y_min) * 0.15))
            y1 = max(0, y_min - pad_y)
            y2 = min(h - 1, y_max + pad_y)
        else:
            y1, y2 = y_min, y_max

        # Orientation (x_edge, y1) -> (x_edge, y2) avec y2 > y1 (ly > 0) pour que
        # l'entrée vers l'intérieur de la zone (x > x_edge) ait signed_dist > 0 (Entrée)
        return ((x_edge, y1), (x_edge, y2))

    def check_point(
        self,
        point: Tuple[int, int],
        frame_shape: Optional[Tuple[int, ...]] = None
    ) -> Dict[str, any]:
        """
        Teste si un point (ex: centre des hanches ou torse) se trouve à l'intérieur d'une zone restreinte.
        Adapte automatiquement le polygone à `frame_shape` si fourni.
        """
        px, py = point
        status = "Autorisé"
        active_zones = []

        for zone in self.zones:
            scaled_pts = self.get_scaled_points(zone, frame_shape)
            if len(scaled_pts) < 3:
                continue
            pts = np.array(scaled_pts, dtype=np.int32)
            dist = cv2.pointPolygonTest(pts, (float(px), float(py)), False)
            if dist >= 0:
                active_zones.append(zone["name"])
                if zone.get("is_restricted", True):
                    status = "Interdit / Intrusion"

        return {
            "status": status,
            "is_intrusion": status == "Interdit / Intrusion",
            "active_zones": active_zones
        }

    def draw_zones(
        self,
        frame: np.ndarray,
        is_intruded: bool = False,
        show_virtual_line: bool = True
    ):
        """
        Dessine les polygones des zones sur la frame avec transparence, adaptation de résolution
        et affichage de la ligne virtuelle de franchissement.
        """
        overlay = frame.copy()
        alpha = 0.25

        for zone in self.zones:
            scaled_pts = self.get_scaled_points(zone, frame.shape)
            if len(scaled_pts) < 3:
                continue
            pts = np.array(scaled_pts, dtype=np.int32).reshape((-1, 1, 2))
            if zone.get("is_restricted", True):
                fill_color = (0, 0, 220) if is_intruded else (0, 165, 255)
                border_color = (0, 0, 255) if is_intruded else (0, 200, 255)
            else:
                fill_color = (0, 200, 0)
                border_color = (0, 255, 0)

            cv2.fillPoly(overlay, [pts], fill_color)
            cv2.polylines(frame, [pts], isClosed=True, color=border_color, thickness=2)

            first_pt = scaled_pts[0]
            label = f"{zone['name']} ({'RESTREINTE' if zone.get('is_restricted') else 'LIBRE'})"
            cv2.putText(
                frame, label, (first_pt[0], max(first_pt[1] - 8, 15)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, border_color, 1, cv2.LINE_AA
            )

        cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)

        if show_virtual_line:
            vline = self.get_virtual_line(frame.shape)
            if vline is not None:
                p1, p2 = vline
                cv2.line(frame, p1, p2, (255, 220, 0), 1, cv2.LINE_AA)
                cv2.circle(frame, p1, 3, (255, 220, 0), -1)
                cv2.circle(frame, p2, 3, (255, 220, 0), -1)

    @staticmethod
    def interactive_draw(video_source: any, output_json: str = "configs/zones.json", zone_name: str = "Zone Restreinte"):
        """
        Outil interactif de dessin de zone à la souris.
        - Clic gauche : Ajouter un sommet
        - Clic droit / Touche 'c' : Valider et fermer le polygone
        - Touche 'r' : Réinitialiser
        - Touche 's' : Sauvegarder dans le fichier JSON (avec résolution de référence et points normalisés)
        - Touche 'q' : Quitter
        """
        cap = cv2.VideoCapture(video_source)
        ret, frame = cap.read()
        cap.release()
        if not ret:
            print("Erreur: Impossible de lire la source vidéo pour le tracé interactif.")
            return

        points = []
        closed = False

        def mouse_callback(event, x, y, flags, param):
            nonlocal closed
            if event == cv2.EVENT_LBUTTONDOWN and not closed:
                points.append((x, y))
            elif event == cv2.EVENT_RBUTTONDOWN and len(points) >= 3:
                closed = True

        window_name = "Traceur interactif de zone - ISTIC Projet 2"
        cv2.namedWindow(window_name)
        cv2.setMouseCallback(window_name, mouse_callback)

        print("=== Instructions Tracé de Zone ===")
        print("  - Clic Gauche : Ajouter un point du polygone")
        print("  - Clic Droit  : Fermer le polygone (minimum 3 points)")
        print("  - Touche 's'  : Sauvegarder dans configs/zones.json")
        print("  - Touche 'r'  : Réinitialiser les points")
        print("  - Touche 'q'  : Quitter")

        while True:
            display = frame.copy()
            for pt in points:
                cv2.circle(display, pt, 4, (0, 0, 255), -1)

            if len(points) > 1:
                pts_arr = np.array(points, dtype=np.int32).reshape((-1, 1, 2))
                cv2.polylines(
                    display, [pts_arr], isClosed=closed,
                    color=(0, 255, 255) if not closed else (0, 0, 255), thickness=2
                )

            if closed:
                cv2.putText(display, "Zone fermee! Appuyez sur 's' pour sauvegarder.", (20, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            else:
                cv2.putText(display, "Cliquez pour tracer les sommets...", (20, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

            cv2.imshow(window_name, display)
            key = cv2.waitKey(20) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('c') and len(points) >= 3:
                closed = True
            elif key == ord('r'):
                points.clear()
                closed = False
            elif key == ord('s') and len(points) >= 3:
                zm = ZoneManager(config_path=None)
                zm.add_zone(
                    name=zone_name,
                    polygon_points=points,
                    is_restricted=True,
                    frame_shape=frame.shape
                )
                zm.save_to_json(output_json)
                print(f"Zone '{zone_name}' sauvegardée avec {len(points)} sommets (Résolution {frame.shape[1]}x{frame.shape[0]}).")
                break

        cv2.destroyAllWindows()
