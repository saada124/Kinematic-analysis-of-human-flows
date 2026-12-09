"""
Module alert_manager.py
Gestionnaire d'alertes actives, synthèse d'alarme sonore WAV en mémoire et capture automatique de snapshots.
- Enregistre des captures HD horodatées dans outputs/alerts/ lors d'intrusions, chutes ou courses suspectes.
- Applique un délai anti-rebond (cooldown) par individu et par type d'alerte pour éviter la redondance.
- Synthétise un signal PCM WAV bicolore (880 Hz / 1175 Hz) en mémoire joué via la carte son principale
  Windows (winsound.PlaySound SND_MEMORY) avec fallback sur MessageBeep, compatible casques et haut-parleurs.
"""

import io
import os
import math
import wave
import struct
import time
import threading
from datetime import datetime
from typing import List, Dict, Tuple, Optional
import cv2
import numpy as np


class AlertManager:
    """
    Gère le déclenchement de preuves visuelles (snapshots), l'alarme sonore et l'historique des incidents.
    """

    _CACHED_ALARM_WAV: Optional[bytes] = None
    _SOUND_LOCK = threading.Lock()

    def __init__(
        self,
        alerts_dir: str = "outputs/alerts",
        cooldown_s: float = 3.0,
        enable_sound: bool = True,
        max_history: int = 50
    ):
        self.alerts_dir = alerts_dir
        self.cooldown_s = cooldown_s
        self.enable_sound = enable_sound
        self.max_history = max_history

        os.makedirs(self.alerts_dir, exist_ok=True)
        # Dictionnaire {(person_id, alert_type): last_trigger_wall_time}
        self._last_trigger: Dict[Tuple[int, str], float] = {}
        self.recent_alerts: List[Dict] = []

        # Pré-génère le buffer audio WAV en mémoire dès l'initialisation
        if AlertManager._CACHED_ALARM_WAV is None:
            AlertManager._CACHED_ALARM_WAV = self.generate_alarm_wav_bytes()

    @staticmethod
    def generate_alarm_wav_bytes(
        freq1_hz: float = 880.0,
        freq2_hz: float = 1174.66,
        pulse_ms: int = 115,
        gap_ms: int = 30,
        sample_rate: int = 44100,
        volume: float = 0.65
    ) -> bytes:
        """
        Génère en mémoire un fichier WAV PCM 16-bit mono contenant une double impulsion
        d'alarme tactique (A5 -> D6) avec enveloppe anti-clic, audible sur toute carte son.
        """
        n_pulse = int(sample_rate * (pulse_ms / 1000.0))
        n_gap = int(sample_rate * (gap_ms / 1000.0))
        fade_len = max(1, int(sample_rate * 0.008))  # 8 ms fade-in / fade-out
        max_amp = int(32767 * max(0.05, min(volume, 1.0)))

        samples: List[int] = []

        # Impulsion 1 (freq1_hz)
        for i in range(n_pulse):
            env = 1.0
            if i < fade_len:
                env = i / fade_len
            elif i > n_pulse - fade_len:
                env = (n_pulse - i) / fade_len
            val = int(max_amp * env * math.sin(2.0 * math.pi * freq1_hz * (i / sample_rate)))
            samples.append(val)

        # Silence intermédiaire
        samples.extend([0] * n_gap)

        # Impulsion 2 (freq2_hz)
        for i in range(n_pulse):
            env = 1.0
            if i < fade_len:
                env = i / fade_len
            elif i > n_pulse - fade_len:
                env = (n_pulse - i) / fade_len
            val = int(max_amp * env * math.sin(2.0 * math.pi * freq2_hz * (i / sample_rate)))
            samples.append(val)

        buf = io.BytesIO()
        with wave.open(buf, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)  # 16 bits
            wf.setframerate(sample_rate)
            wf.writeframes(struct.pack(f"<{len(samples)}h", *samples))

        return buf.getvalue()

    @classmethod
    def get_alarm_wav_bytes(cls) -> bytes:
        """Retourne le buffer WAV de l'alarme sonore (utile pour lecture OS et Web Audio Streamlit)."""
        if cls._CACHED_ALARM_WAV is None:
            cls._CACHED_ALARM_WAV = cls.generate_alarm_wav_bytes()
        return cls._CACHED_ALARM_WAV

    @staticmethod
    def _sanitize_tag(alert_str: str) -> str:
        """Nettoie le nom d'alerte pour générer un nom de fichier valide."""
        tag = alert_str.split("(")[0].strip().replace(" ", "_")
        return "".join(ch for ch in tag if ch.isalnum() or ch in ("_", "-"))[:32] or "INCIDENT"

    @classmethod
    def _play_beep_async(cls):
        """
        Émet une alarme sonore non bloquante sur le périphérique audio principal Windows
        via winsound.PlaySound(SND_MEMORY) avec fallback sur MessageBeep et Beep.
        """
        wav_data = cls.get_alarm_wav_bytes()

        def _beep():
            if not cls._SOUND_LOCK.acquire(blocking=False):
                return
            try:
                import winsound
                try:
                    winsound.PlaySound(wav_data, winsound.SND_MEMORY)
                    return
                except Exception as err_play:
                    print(f"[AlertManager] Avertissement PlaySound: {err_play}, bascule sur MessageBeep.")
                try:
                    winsound.MessageBeep(winsound.MB_ICONEXCLAMATION)
                    return
                except Exception:
                    pass
                winsound.Beep(1100, 180)
            except Exception as exc:
                print(f"[AlertManager] Audio indisponible sur ce système : {exc}")
            finally:
                cls._SOUND_LOCK.release()

        threading.Thread(target=_beep, daemon=True).start()

    @classmethod
    def play_test_beep(cls) -> bool:
        """Déclenche immédiatement un test sonore d'alarme."""
        cls._play_beep_async()
        return True

    def process_alerts(
        self,
        annotated_frame: np.ndarray,
        person_id: int,
        alerts: List[str],
        speed_m_s: float,
        movement_state: str,
        zone_names: List[str],
        timestamp_s: float
    ) -> Optional[str]:
        """
        Vérifie si une alerte doit déclencher une capture snapshot dans outputs/alerts/ et un bip sonore.
        Retourne le chemin du snapshot s'il a été créé, sinon None.
        """
        if not alerts:
            return None

        now = time.time()
        triggered_new = False
        primary_tag = self._sanitize_tag(alerts[0])

        for al in alerts:
            tag = self._sanitize_tag(al)
            key = (person_id, tag)
            last_t = self._last_trigger.get(key, 0.0)
            if (now - last_t) >= self.cooldown_s:
                self._last_trigger[key] = now
                triggered_new = True

        if not triggered_new:
            return None

        # Création du nom de fichier horodaté
        dt_str = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
        filename = f"ALERT_{dt_str}_{primary_tag}_ID{person_id}.jpg"
        filepath = os.path.join(self.alerts_dir, filename)

        # Ajout d'un filigrane horodaté sur le snapshot
        snap = annotated_frame.copy()
        stamp_text = f"{datetime.now().strftime('%Y-%m-%d %H:%M:%S')} | t={timestamp_s:.1f}s"
        cv2.putText(
            snap, stamp_text, (max(snap.shape[1] - 320, 10), snap.shape[0] - 15),
            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (230, 230, 230), 1, cv2.LINE_AA
        )
        cv2.imwrite(filepath, snap)

        if self.enable_sound:
            self._play_beep_async()

        record = {
            "time_wall": datetime.now().strftime("%H:%M:%S"),
            "timestamp_s": round(timestamp_s, 2),
            "person_id": person_id,
            "alerts": list(alerts),
            "movement": movement_state,
            "speed_m_s": round(speed_m_s, 2),
            "zone": ", ".join(zone_names) if zone_names else "Zone surveillée",
            "snapshot": filepath
        }
        self.recent_alerts.insert(0, record)
        if len(self.recent_alerts) > self.max_history:
            self.recent_alerts = self.recent_alerts[:self.max_history]

        return filepath

    @staticmethod
    def list_saved_snapshots(alerts_dir: str = "outputs/alerts", limit: int = 12) -> List[str]:
        """Liste les captures d'alertes les plus récentes sur le disque."""
        if not os.path.exists(alerts_dir):
            return []
        files = [
            os.path.join(alerts_dir, f)
            for f in os.listdir(alerts_dir)
            if f.lower().endswith((".jpg", ".jpeg", ".png"))
        ]
        files.sort(key=os.path.getmtime, reverse=True)
        return files[:limit]
