"""
Module tracker.py
Suivi multi-personnes avec identités persistantes (MOT - Multi-Object Tracking).
- Filtre de Kalman linéaire 2D à vitesse constante [x, y, vx, vy] par individu
- Association optimale par algorithme hongrois (distance de Kalman + IoU des boîtes)
- Cycle de vie Tentative -> Confirmé (min_hits) pour filtrer les détections parasites éphémères
- Isolation complète des moteurs (KinematicsEngine, EventDetector, SequenceBuffer) par piste
"""

from collections import deque
from typing import List, Dict, Tuple, Optional
import numpy as np
from scipy.optimize import linear_sum_assignment

from src.kinematics import KinematicsEngine
from src.event_detector import EventDetector
from src.dataset import SequenceBuffer


def compute_iou(box_a: Tuple[int, int, int, int], box_b: Tuple[int, int, int, int]) -> float:
    """Calcule l'Intersection over Union (IoU) entre deux boîtes (xmin, ymin, xmax, ymax)."""
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b

    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)

    iw = max(0, ix2 - ix1)
    ih = max(0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0

    area_a = max(0, ax2 - ax1) * max(0, ay2 - ay1)
    area_b = max(0, bx2 - bx1) * max(0, by2 - by1)
    union = area_a + area_b - inter
    return float(inter / union) if union > 0 else 0.0


class KalmanFilter2D:
    """
    Filtre de Kalman linéaire 2D (modèle à vitesse constante).
    Vecteur d'état : x = [px, py, vx, vy]^T
    """

    def __init__(self, init_pos: Tuple[float, float], process_noise: float = 1.5, measurement_noise: float = 12.0):
        # État initial [x, y, vx, vy]
        self.x = np.array([[float(init_pos[0])], [float(init_pos[1])], [0.0], [0.0]], dtype=np.float64)

        # Matrice de transition (dt = 1 frame)
        self.F = np.array([
            [1.0, 0.0, 1.0, 0.0],
            [0.0, 1.0, 0.0, 1.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0]
        ], dtype=np.float64)

        # Matrice d'observation H (on mesure uniquement la position px, py)
        self.H = np.array([
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0]
        ], dtype=np.float64)

        # Covariance initiale P (incertitude forte sur la vitesse initiale)
        self.P = np.diag([10.0, 10.0, 100.0, 100.0]).astype(np.float64)

        # Bruit de processus Q et bruit de mesure R
        self.Q = np.diag([process_noise, process_noise, process_noise * 2.0, process_noise * 2.0]).astype(np.float64)
        self.R = np.diag([measurement_noise, measurement_noise]).astype(np.float64)
        self.I = np.eye(4, dtype=np.float64)

    def predict(self) -> Tuple[float, float]:
        """Phase de prédiction : x_k|k-1 = F x_k-1, P_k|k-1 = F P F^T + Q."""
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + self.Q
        return (float(self.x[0, 0]), float(self.x[1, 0]))

    def update(self, measurement: Tuple[float, float]) -> Tuple[int, int]:
        """Phase de mise à jour (correction de Kalman) à partir de la mesure z = [mx, my]^T."""
        z = np.array([[float(measurement[0])], [float(measurement[1])]], dtype=np.float64)
        y = z - (self.H @ self.x)  # Innovation
        S = self.H @ self.P @ self.H.T + self.R
        K = self.P @ self.H.T @ np.linalg.inv(S)  # Gain de Kalman

        self.x = self.x + (K @ y)
        self.P = (self.I - K @ self.H) @ self.P
        return (int(round(self.x[0, 0])), int(round(self.x[1, 0])))

    def get_position(self) -> Tuple[float, float]:
        return (float(self.x[0, 0]), float(self.x[1, 0]))


class PersonTrack:
    """
    Représente une personne suivie dans le temps avec filtre de Kalman 2D,
    cycle de vie (Tentative / Confirmée) et moteurs cinématique + IA dédiés.
    """

    def __init__(
        self,
        track_id: int,
        centroid: Tuple[int, int],
        bbox: Tuple[int, int, int, int],
        pose: List[Dict[str, float]],
        point_source: str,
        fps: float = 25.0,
        pixels_per_meter: float = 120.0,
        running_speed_m_s: float = 2.0,
        loitering_time_s: float = 6.0,
        fall_angle_deg: float = 55.0,
        virtual_line: Optional[Tuple[Tuple[int, int], Tuple[int, int]]] = None,
        seq_len: int = 30
    ):
        self.track_id = track_id
        self.kalman = KalmanFilter2D(centroid)
        self.centroid = centroid
        self.bbox = bbox
        self.pose = pose
        self.point_source = point_source

        self.hits = 1
        self.age = 1
        self.time_since_update = 0

        self.kinematics = KinematicsEngine(fps=fps, pixels_per_meter=pixels_per_meter, smoothing_window=5)
        self.event_detector = EventDetector(
            running_speed_m_s=running_speed_m_s,
            loitering_time_s=loitering_time_s,
            fall_angle_deg=fall_angle_deg,
            virtual_line=virtual_line
        )
        self.seq_buffer = SequenceBuffer(seq_len=seq_len, fps=fps)
        self.prob_history = deque(maxlen=7)

    def predict(self) -> Tuple[float, float]:
        """Avance le filtre de Kalman d'un pas de temps."""
        self.age += 1
        return self.kalman.predict()

    def update(
        self,
        centroid: Tuple[int, int],
        bbox: Tuple[int, int, int, int],
        pose: List[Dict[str, float]],
        point_source: str
    ):
        """Corrige le filtre de Kalman et met à jour les métadonnées de la piste."""
        self.centroid = self.kalman.update(centroid)
        self.bbox = bbox
        self.pose = pose
        self.point_source = point_source
        self.hits += 1
        self.time_since_update = 0

    def mark_missed(self):
        """Incrémente le compteur d'occlusion et conserve la position prédite par Kalman."""
        self.time_since_update += 1
        px, py = self.kalman.get_position()
        self.centroid = (int(round(px)), int(round(py)))
        # Amortissement progressif de la vitesse si l'occlusion se prolonge
        self.kalman.x[2, 0] *= 0.85
        self.kalman.x[3, 0] *= 0.85


class MultiPersonTracker:
    """
    Gestionnaire de suivi multi-personnes (Kalman 2D + Algorithme Hongrois + Confirmation).
    """

    def __init__(
        self,
        max_age: int = 20,
        min_hits: int = 1,
        max_coast_frames: int = 2,
        max_distance_px: float = 150.0,
        fps: float = 25.0,
        pixels_per_meter: float = 120.0,
        running_speed_m_s: float = 2.0,
        loitering_time_s: float = 6.0,
        fall_angle_deg: float = 55.0,
        virtual_line: Optional[Tuple[Tuple[int, int], Tuple[int, int]]] = None,
        seq_len: int = 30
    ):
        self.max_age = max_age
        self.min_hits = max(1, int(min_hits))
        self.max_coast_frames = max(0, int(max_coast_frames))
        self.max_distance_px = max_distance_px
        self.fps = fps
        self.pixels_per_meter = pixels_per_meter
        self.running_speed_m_s = running_speed_m_s
        self.loitering_time_s = loitering_time_s
        self.fall_angle_deg = fall_angle_deg
        self.virtual_line = virtual_line
        self.seq_len = seq_len

        self.tracks: List[PersonTrack] = []
        self.next_id = 1
        self._retired_entries: int = 0
        self._retired_exits: int = 0

    def update_params(
        self,
        pixels_per_meter: Optional[float] = None,
        running_speed_m_s: Optional[float] = None,
        loitering_time_s: Optional[float] = None,
        fall_angle_deg: Optional[float] = None,
        virtual_line: Optional[Tuple[Tuple[int, int], Tuple[int, int]]] = None
    ):
        if pixels_per_meter is not None:
            self.pixels_per_meter = max(float(pixels_per_meter), 1.0)
        if running_speed_m_s is not None:
            self.running_speed_m_s = float(running_speed_m_s)
        if loitering_time_s is not None:
            self.loitering_time_s = float(loitering_time_s)
        if fall_angle_deg is not None:
            self.fall_angle_deg = float(fall_angle_deg)
        if virtual_line is not None:
            self.virtual_line = virtual_line

        for trk in self.tracks:
            trk.kinematics.pixels_per_meter = self.pixels_per_meter
            trk.event_detector.running_speed_m_s = self.running_speed_m_s
            trk.event_detector.loitering_time_s = self.loitering_time_s
            trk.event_detector.fall_angle_deg = self.fall_angle_deg
            if virtual_line is not None:
                trk.event_detector.virtual_line = self.virtual_line

    def _prune_expired_tracks(self):
        """Supprime les pistes expirées tout en archivant leurs compteurs d'entrées/sorties."""
        alive: List[PersonTrack] = []
        for t in self.tracks:
            if t.time_since_update <= self.max_age:
                alive.append(t)
            else:
                self._retired_entries += t.event_detector.entry_count
                self._retired_exits += t.event_detector.exit_count
        self.tracks = alive

    def _create_track(self, det: Dict) -> PersonTrack:
        track = PersonTrack(
            track_id=self.next_id,
            centroid=det["centroid"],
            bbox=det["bbox"],
            pose=det["pose"],
            point_source=det["point_source"],
            fps=self.fps,
            pixels_per_meter=self.pixels_per_meter,
            running_speed_m_s=self.running_speed_m_s,
            loitering_time_s=self.loitering_time_s,
            fall_angle_deg=self.fall_angle_deg,
            virtual_line=self.virtual_line,
            seq_len=self.seq_len
        )
        self.next_id += 1
        return track

    def update(self, detections: List[Dict]) -> List[PersonTrack]:
        """
        Prédit les pistes (Kalman), associe les détections (Hongrois), gère les occlusions,
        et retourne les pistes actives confirmées (hits >= min_hits).
        """
        # 1. Prédiction Kalman pour toutes les pistes existantes
        predicted_positions = [trk.predict() for trk in self.tracks]

        if len(self.tracks) == 0:
            for det in detections:
                self.tracks.append(self._create_track(det))
            return [t for t in self.tracks if t.time_since_update == 0 and t.hits >= self.min_hits]

        if len(detections) == 0:
            for trk in self.tracks:
                trk.mark_missed()
            self._prune_expired_tracks()
            return []

        # 2. Matrice de coût (Distance prédite Kalman + IoU)
        num_tracks = len(self.tracks)
        num_dets = len(detections)
        cost_matrix = np.full((num_tracks, num_dets), fill_value=1e6, dtype=np.float32)

        for i, trk in enumerate(self.tracks):
            pred_cx, pred_cy = predicted_positions[i]
            for j, det in enumerate(detections):
                dcx, dcy = det["centroid"]
                dist = float(np.hypot(pred_cx - dcx, pred_cy - dcy))
                iou = compute_iou(trk.bbox, det["bbox"])

                if dist <= self.max_distance_px or iou >= 0.15:
                    norm_dist = min(dist / self.max_distance_px, 1.5)
                    cost_matrix[i, j] = 0.65 * norm_dist + 0.35 * (1.0 - iou)

        # 3. Association optimale (Algorithme Hongrois)
        row_ind, col_ind = linear_sum_assignment(cost_matrix)
        matched_tracks, matched_dets = set(), set()

        for r, c in zip(row_ind, col_ind):
            if cost_matrix[r, c] < 1e5:
                det = detections[c]
                self.tracks[r].update(
                    centroid=det["centroid"],
                    bbox=det["bbox"],
                    pose=det["pose"],
                    point_source=det["point_source"]
                )
                matched_tracks.add(r)
                matched_dets.add(c)

        for i, trk in enumerate(self.tracks):
            if i not in matched_tracks:
                trk.mark_missed()

        for j, det in enumerate(detections):
            if j not in matched_dets:
                self.tracks.append(self._create_track(det))

        # 4. Nettoyage des pistes expirées avec archivage des compteurs
        self._prune_expired_tracks()

        return [t for t in self.tracks if t.time_since_update == 0 and t.hits >= self.min_hits]

    def get_total_entries_exits(self) -> Tuple[int, int]:
        entries = self._retired_entries + sum(t.event_detector.entry_count for t in self.tracks)
        exits = self._retired_exits + sum(t.event_detector.exit_count for t in self.tracks)
        return entries, exits
