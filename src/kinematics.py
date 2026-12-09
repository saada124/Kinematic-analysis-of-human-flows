"""
Module kinematics.py
Calcul et analyse cinématique des flux humains (WP3).
- Trajectoire temporelle du point suivi (hanches / torse)
- Lissage du signal par moyenne mobile (Moving Average)
- Vitesse instantanée en px/s et en m/s :
    * Mode Homographie (si world_pos_m fourni) : distance euclidienne réelle au sol en mètres
    * Mode Scalaire (fallback) : conversion via pixels_per_meter
- Vitesse verticale (vy_px_s) pour la détection dynamique de chute (FSM 3 phases)
- Accélération, direction du mouvement et temps de séjour par zone
"""

from collections import deque
from typing import Tuple, List, Optional, Dict
import numpy as np


class KinematicsEngine:
    """
    Moteur de calcul cinématique pour une personne suivie.
    """

    def __init__(self, fps: float = 25.0, pixels_per_meter: float = 120.0, smoothing_window: int = 5):
        self.fps = max(float(fps), 1.0)
        self.dt = 1.0 / self.fps
        self.pixels_per_meter = max(float(pixels_per_meter), 1.0)
        self.smoothing_window = smoothing_window

        self.history_raw = deque(maxlen=60)
        self.history_smooth = deque(maxlen=60)
        self.history_world_raw = deque(maxlen=60)
        self.history_world_smooth = deque(maxlen=60)
        self.speed_history = deque(maxlen=60)

        self.zone_entry_timestamps: Dict[str, float] = {}
        self.current_time: float = 0.0

    def update(
        self,
        hip_center: Tuple[int, int],
        current_zones: List[str],
        world_pos_m: Optional[Tuple[float, float]] = None
    ) -> Dict[str, any]:
        """
        Met à jour l'état cinématique avec la nouvelle position pixel et (optionnellement)
        la position projetée au sol en mètres (homographie).
        """
        self.current_time += self.dt
        self.history_raw.append(hip_center)

        # 1. Lissage par moyenne mobile en coordonnées image
        recent_pts = list(self.history_raw)[-self.smoothing_window:]
        smooth_x = int(np.mean([pt[0] for pt in recent_pts]))
        smooth_y = int(np.mean([pt[1] for pt in recent_pts]))
        self.history_smooth.append((smooth_x, smooth_y))

        # Lissage optionnel en coordonnées monde (mètres)
        smooth_world = None
        if world_pos_m is not None:
            self.history_world_raw.append(world_pos_m)
            recent_w = list(self.history_world_raw)[-self.smoothing_window:]
            smooth_world = (
                float(np.mean([p[0] for p in recent_w])),
                float(np.mean([p[1] for p in recent_w]))
            )
            self.history_world_smooth.append(smooth_world)

        # 2. Calcul de la vitesse instantanée (px/s, vy_px_s, m/s)
        speed_px_s = 0.0
        vy_px_s = 0.0
        speed_m_s = 0.0
        acceleration_m_s2 = 0.0
        direction_deg = 0.0

        if len(self.history_smooth) >= 2:
            p_prev = self.history_smooth[-2]
            p_curr = self.history_smooth[-1]
            dx = p_curr[0] - p_prev[0]
            dy = p_curr[1] - p_prev[1]
            dist_px = float(np.hypot(dx, dy))

            speed_px_s = dist_px / self.dt
            vy_px_s = dy / self.dt  # Positif vers le bas de l'image (chute)
            direction_deg = float(np.degrees(np.arctan2(dy, dx)))

            # Si homographie active, vitesse métrique exacte au sol
            if len(self.history_world_smooth) >= 2 and world_pos_m is not None:
                w_prev = self.history_world_smooth[-2]
                w_curr = self.history_world_smooth[-1]
                dist_m = float(np.hypot(w_curr[0] - w_prev[0], w_curr[1] - w_prev[1]))
                speed_m_s = dist_m / self.dt
            else:
                speed_m_s = speed_px_s / self.pixels_per_meter

            # 3. Calcul de l'accélération
            if len(self.speed_history) >= 1:
                acceleration_m_s2 = (speed_m_s - self.speed_history[-1]) / self.dt

        self.speed_history.append(speed_m_s)

        # 4. Temps de séjour dans chaque zone active
        dwell_times = {}
        active_zone_set = set(current_zones)
        for z in active_zone_set:
            if z not in self.zone_entry_timestamps:
                self.zone_entry_timestamps[z] = self.current_time
            dwell_times[z] = self.current_time - self.zone_entry_timestamps[z]

        for z in list(self.zone_entry_timestamps.keys()):
            if z not in active_zone_set:
                del self.zone_entry_timestamps[z]

        return {
            "position": (smooth_x, smooth_y),
            "world_position_m": smooth_world,
            "speed_px_s": speed_px_s,
            "vy_px_s": vy_px_s,
            "speed_m_s": speed_m_s,
            "acceleration_m_s2": acceleration_m_s2,
            "direction_deg": direction_deg,
            "dwell_times": dwell_times,
            "trajectory": list(self.history_smooth),
            "current_time": self.current_time
        }

    def reset(self):
        self.history_raw.clear()
        self.history_smooth.clear()
        self.history_world_raw.clear()
        self.history_world_smooth.clear()
        self.speed_history.clear()
        self.zone_entry_timestamps.clear()
        self.current_time = 0.0
