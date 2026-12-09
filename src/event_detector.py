"""
Module event_detector.py
Détection d'événements avancée basée sur une machine à états finis (FSM) et règles heuristiques (WP4+).
Améliorations techniques :
- Détection dynamique de chute en 3 phases (DEBOUT -> CHUTE_LIBRE -> IMPACT -> CHUTE_CONFIRMEE)
  éliminant les faux positifs (se baisser pour ramasser un objet ou lacer ses chaussures).
- Franchissement de ligne virtuelle avec bande morte d'hystérésis anti-rebond.
"""

from typing import Dict, List, Tuple, Optional
import numpy as np


class EventDetector:
    """
    Moteur de règles et machine à états finis pour la classification des comportements
    et le déclenchement d'alertes de sécurité fiables.
    """

    def __init__(
        self,
        running_speed_m_s: float = 2.0,
        stationary_speed_m_s: float = 0.3,
        loitering_time_s: float = 8.0,
        fall_angle_deg: float = 55.0,
        fall_drop_vy_px_s: float = 130.0,
        fall_confirm_duration_s: float = 1.2,
        virtual_line: Optional[Tuple[Tuple[int, int], Tuple[int, int]]] = None,
        line_hysteresis_px: float = 14.0
    ):
        self.running_speed_m_s = running_speed_m_s
        self.stationary_speed_m_s = stationary_speed_m_s
        self.loitering_time_s = loitering_time_s
        self.fall_angle_deg = fall_angle_deg
        self.fall_drop_vy_px_s = fall_drop_vy_px_s
        self.fall_confirm_duration_s = fall_confirm_duration_s
        self.virtual_line = virtual_line
        self.line_hysteresis_px = line_hysteresis_px

        # Machine à états finis (FSM) pour la chute dynamique
        self.fall_fsm_state: str = "DEBOUT"
        self._state_enter_time: float = 0.0
        self._impact_immobile_start: Optional[float] = None

        # Compteurs de flux avec hystérésis
        self.entry_count = 0
        self.exit_count = 0
        self._last_confirmed_side: Optional[int] = None

    @staticmethod
    def calculate_torso_inclination(pose: List[Dict[str, float]], frame_shape: Tuple[int, ...]) -> float:
        """
        Calcule l'angle d'inclinaison du tronc par rapport à la verticale (en degrés).
        Un corps debout a un angle proche de 0° ; un corps au sol/couché a un angle > 55°.
        """
        h, w = frame_shape[:2]
        sh_x = ((pose[11]["x"] + pose[12]["x"]) / 2.0) * w
        sh_y = ((pose[11]["y"] + pose[12]["y"]) / 2.0) * h
        hip_x = ((pose[23]["x"] + pose[24]["x"]) / 2.0) * w
        hip_y = ((pose[23]["y"] + pose[24]["y"]) / 2.0) * h

        dx = abs(sh_x - hip_x)
        dy = abs(sh_y - hip_y)
        angle_rad = np.arctan2(dx, dy + 1e-6)
        return float(np.degrees(angle_rad))

    @staticmethod
    def calculate_bbox_aspect_ratio(pose: List[Dict[str, float]], frame_shape: Tuple[int, ...]) -> float:
        """Calcule le ratio largeur/hauteur du corps (> 1.1 indique une posture allongée)."""
        h, w = frame_shape[:2]
        xs = [lm["x"] * w for lm in pose[11:] if lm.get("visibility", 1.0) > 0.3]
        ys = [lm["y"] * h for lm in pose[11:] if lm.get("visibility", 1.0) > 0.3]
        if len(xs) < 4:
            return 0.5
        bw = max(xs) - min(xs)
        bh = max(ys) - min(ys)
        return float(bw / (bh + 1e-6))

    def _update_fall_fsm(
        self,
        torso_angle: float,
        vy_px_s: float,
        speed_m_s: float,
        aspect_ratio: float,
        current_time: float
    ) -> str:
        """
        Met à jour la machine à états finis (FSM) de détection dynamique de chute :
        - DEBOUT -> CHUTE_LIBRE : descente verticale rapide (vy_px_s > seuil)
        - CHUTE_LIBRE -> IMPACT : bascule horizontale (angle > seuil ou corps allongé)
        - DEBOUT -> IMPACT : posture horizontale directe (personne déjà au sol)
        - IMPACT -> CHUTE_CONFIRMEE : immobilité prolongée au sol >= fall_confirm_duration_s
        - Rétablissement automatique vers DEBOUT si la personne se redresse (anti faux positifs)
        """
        is_horizontal = (torso_angle > self.fall_angle_deg) or (aspect_ratio > 1.25 and torso_angle > 40.0)
        is_upright = torso_angle < max(self.fall_angle_deg - 15.0, 30.0)
        is_immobile = speed_m_s < max(self.stationary_speed_m_s, 0.40)

        if self.fall_fsm_state == "DEBOUT":
            if vy_px_s > self.fall_drop_vy_px_s:
                self.fall_fsm_state = "CHUTE_LIBRE"
                self._state_enter_time = current_time
                self._impact_immobile_start = None
            elif is_horizontal:
                self.fall_fsm_state = "IMPACT"
                self._state_enter_time = current_time
                self._impact_immobile_start = current_time if is_immobile else None

        elif self.fall_fsm_state == "CHUTE_LIBRE":
            if is_horizontal:
                self.fall_fsm_state = "IMPACT"
                self._state_enter_time = current_time
                self._impact_immobile_start = current_time if is_immobile else None
            elif (current_time - self._state_enter_time) > 1.0 and is_upright:
                # Simple accroupissement ou mouvement brusque sans chute -> retour DEBOUT
                self.fall_fsm_state = "DEBOUT"

        elif self.fall_fsm_state == "IMPACT":
            if is_upright:
                # La personne s'est relevée rapidement (ex: ramasser un objet) -> faux positif éliminé
                self.fall_fsm_state = "DEBOUT"
                self._impact_immobile_start = None
            elif is_immobile:
                if self._impact_immobile_start is None:
                    self._impact_immobile_start = current_time
                elif (current_time - self._impact_immobile_start) >= self.fall_confirm_duration_s:
                    self.fall_fsm_state = "CHUTE_CONFIRMEE"
                    self._state_enter_time = current_time
            else:
                self._impact_immobile_start = None

        elif self.fall_fsm_state == "CHUTE_CONFIRMEE":
            if is_upright:
                self.fall_fsm_state = "DEBOUT"
                self._impact_immobile_start = None

        return self.fall_fsm_state

    def check_virtual_line_crossing(self, curr_pos: Tuple[int, int]):
        """
        Détecte le franchissement directionnel d'une ligne virtuelle avec bande morte
        d'hystérésis (+/- line_hysteresis_px) pour empêcher les doubles comptages.
        """
        if not self.virtual_line:
            return

        (x1, y1), (x2, y2) = self.virtual_line
        lx, ly = float(x2 - x1), float(y2 - y1)
        line_len = float(np.hypot(lx, ly))
        if line_len < 1.0:
            return

        # Distance algébrique perpendiculaire à la droite orientée
        signed_dist = ((curr_pos[0] - x1) * ly - (curr_pos[1] - y1) * lx) / line_len

        if signed_dist > self.line_hysteresis_px:
            new_side = 1
        elif signed_dist < -self.line_hysteresis_px:
            new_side = -1
        else:
            return  # Dans la zone morte d'hystérésis : on ignore

        if self._last_confirmed_side is not None and new_side != self._last_confirmed_side:
            if new_side == 1:
                self.entry_count += 1
            else:
                self.exit_count += 1

        self._last_confirmed_side = new_side

    def evaluate(
        self,
        pose: List[Dict[str, float]],
        frame_shape: Tuple[int, ...],
        kinematics_data: Dict[str, any],
        zone_data: Dict[str, any]
    ) -> Dict[str, any]:
        """Évalue les règles heuristiques et la FSM dynamique sur la frame courante."""
        speed = kinematics_data["speed_m_s"]
        vy_px_s = kinematics_data.get("vy_px_s", 0.0)
        current_time = kinematics_data.get("current_time", 0.0)
        dwell_times = kinematics_data["dwell_times"]
        trajectory = kinematics_data["trajectory"]
        is_intrusion = zone_data["is_intrusion"]

        # 1. Machine à états finis pour la chute dynamique
        torso_angle = self.calculate_torso_inclination(pose, frame_shape)
        aspect_ratio = self.calculate_bbox_aspect_ratio(pose, frame_shape)
        fsm_state = self._update_fall_fsm(torso_angle, vy_px_s, speed, aspect_ratio, current_time)

        if fsm_state in ("IMPACT", "CHUTE_CONFIRMEE"):
            movement_state = "Chute"
        elif speed > self.running_speed_m_s:
            movement_state = "Course"
        elif speed < self.stationary_speed_m_s:
            movement_state = "Immobile"
        else:
            movement_state = "Marche"

        # 2. Génération des alertes de sécurité
        alerts = []
        if is_intrusion:
            alerts.append("INTRUSION_ZONE_RESTREINTE")

        for zone_name, duration in dwell_times.items():
            if duration >= self.loitering_time_s:
                alerts.append(f"STATIONNEMENT_PROLONGE ({zone_name}: {int(duration)}s)")

        if movement_state == "Course" and is_intrusion:
            alerts.append("FUITE_OU_COURSE_SUSPECTE")

        if fsm_state == "CHUTE_CONFIRMEE":
            alerts.append("CHUTE_CONFIRMEE")

        # 3. Comptage par ligne virtuelle avec hystérésis
        if len(trajectory) >= 1:
            self.check_virtual_line_crossing(trajectory[-1])

        return {
            "movement_state_rule": movement_state,
            "fall_fsm_state": fsm_state,
            "torso_angle_deg": torso_angle,
            "alerts": alerts,
            "has_alert": len(alerts) > 0,
            "entries": self.entry_count,
            "exits": self.exit_count
        }
