"""
Point d'entrée principal CLI (main.py) - ISTIC Projet 2
Pipeline complet multi-personnes d'analyse cinématique des flux humains et sécurisation passive.

Usage :
    python main.py --video data/test_samples/person_walking.mp4 --headless
    python main.py --webcam 0 --num-poses 3 --model lstm
    python main.py --webcam 0 --draw-zone
"""

import os
import time
import argparse
import cv2

from src.zone_manager import ZoneManager
from src.homography import HomographyCalibrator
from src.pipeline import SurveillancePipeline, sanitize_fps
from src.alert_manager import AlertManager


def run_pipeline(
    video_source: any,
    config_zone: str = "configs/zones.json",
    config_homography: str = "configs/homography.json",
    output_video_path: str = "outputs/annotated_output.mp4",
    model_type: str = "mlp",
    num_poses: int = 5,
    enable_sound: bool = True,
    show_radar: bool = True,
    headless: bool = False,
    max_frames: int = None
):
    print("=" * 65)
    print("  ISTIC GLSI3 - Projet 2 : Sécurisation Passive Multi-Personnes")
    print("=" * 65)

    cap = cv2.VideoCapture(video_source)
    if not cap.isOpened():
        raise RuntimeError(f"Impossible d'ouvrir la source vidéo : {video_source}")

    fps = sanitize_fps(cap.get(cv2.CAP_PROP_FPS), default_fps=25.0)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    print(f"[1/3] Flux ouvert : {width}x{height} @ {fps:.1f} FPS (Frames: {total_frames})")
    print(f"[2/3] Initialisation du pipeline (Modèle={model_type.upper()}, Max poses={num_poses})...")

    pipeline = SurveillancePipeline(
        frame_shape=(height, width),
        fps=fps,
        num_poses=num_poses,
        model_type=model_type,
        config_zone=config_zone,
        config_homography=config_homography,
        enable_sound=enable_sound,
        overwrite_log=True
    )

    os.makedirs(os.path.dirname(output_video_path), exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    video_writer = cv2.VideoWriter(output_video_path, fourcc, fps, (width, height))

    print(f"[3/3] Traitement en cours -> Sortie : {output_video_path}")

    frame_idx = 0
    t_start = time.time()
    last_frame_bgr = None
    total_snapshots = 0

    try:
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret or (max_frames and frame_idx >= max_frames):
                break

            frame_idx += 1
            last_frame_bgr = frame.copy()
            timestamp_s = frame_idx / fps

            elapsed_so_far = max(time.time() - t_start, 1e-3)
            live_fps = frame_idx / elapsed_so_far

            annotated, telemetry = pipeline.process_frame(
                frame=frame,
                frame_idx=frame_idx,
                timestamp_s=timestamp_s,
                measured_fps=live_fps,
                show_radar=show_radar
            )
            total_snapshots += len(telemetry["new_snapshots"])

            video_writer.write(annotated)

            if not headless:
                cv2.imshow("ISTIC Projet 2 - Surveillance Passive", annotated)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    print("Arrêt demandé par l'utilisateur.")
                    break

            if frame_idx % 30 == 0:
                print(
                    f"  -> Frame {frame_idx}/{total_frames} | Suivis: {telemetry['person_count']} | "
                    f"Intrusion: {telemetry['is_intrusion']} | FPS: {live_fps:.1f}"
                )

    finally:
        cap.release()
        video_writer.release()
        if not headless:
            cv2.destroyAllWindows()

    elapsed = time.time() - t_start
    real_fps = frame_idx / max(elapsed, 0.001)

    print("\n" + "=" * 65)
    print("  Traitement terminé avec succès !")
    print(f"  - Frames traitées    : {frame_idx}")
    print(f"  - Performance réelle : {real_fps:.1f} FPS ({elapsed:.2f}s)")
    print(f"  - Snapshots d'alerte : {total_snapshots} (dans outputs/alerts/)")
    print(f"  - Vidéo annotée      : {output_video_path}")
    print("=" * 65)

    if last_frame_bgr is not None:
        heatmap_overlay = pipeline.heatmap_gen.generate_heatmap_overlay(last_frame_bgr)
        cv2.imwrite("outputs/heatmaps/heatmap_overlay.png", heatmap_overlay)
        pipeline.heatmap_gen.save_plot("outputs/heatmaps/final_heatmap.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="ISTIC GLSI3 - Projet 2 : Sécurisation passive")
    parser.add_argument("--video", type=str, default="data/test_samples/person_walking.mp4",
                        help="Chemin de la vidéo d'entrée")
    parser.add_argument("--webcam", type=int, default=None,
                        help="Index de la webcam (ex: 0)")
    parser.add_argument("--config-zone", type=str, default="configs/zones.json",
                        help="Fichier de configuration des zones JSON")
    parser.add_argument("--config-homography", type=str, default="configs/homography.json",
                        help="Fichier de calibration homographique 2D JSON")
    parser.add_argument("--output", type=str, default="outputs/annotated_output.mp4",
                        help="Chemin de la vidéo de sortie annotée")
    parser.add_argument("--model", type=str, default="mlp", choices=["mlp", "cnn1d", "lstm"],
                        help="Modèle neuronal utilisé (mlp, cnn1d, lstm)")
    parser.add_argument("--num-poses", type=int, default=5,
                        help="Nombre maximal de personnes suivies simultanément")
    parser.add_argument("--sound", action="store_true", default=True,
                        help="Active l'alarme sonore lors des alertes (activé par défaut)")
    parser.add_argument("--no-sound", action="store_true",
                        help="Désactive l'alarme sonore lors des alertes")
    parser.add_argument("--test-sound", action="store_true",
                        help="Joue un test de l'alarme sonore WAV et quitte")
    parser.add_argument("--no-radar", action="store_true",
                        help="Désactive la mini-carte radar 2D (Bird's-Eye View)")
    parser.add_argument("--headless", action="store_true",
                        help="Désactive l'affichage graphique OpenCV")
    parser.add_argument("--draw-zone", action="store_true",
                        help="Ouvre l'outil interactif de tracé de zone à la souris")
    parser.add_argument("--calibrate-homography", action="store_true",
                        help="Ouvre l'outil de calibration au sol 4 points (Homographie)")

    args = parser.parse_args()
    source = args.webcam if args.webcam is not None else args.video

    if args.test_sound:
        print("[Test Audio] Déclenchement de l'alarme sonore WAV (880Hz / 1175Hz)...")
        AlertManager.play_test_beep()
        time.sleep(0.5)
        print("[Test Audio] Terminé.")
    elif args.draw_zone:
        ZoneManager.interactive_draw(source, output_json=args.config_zone)
    elif args.calibrate_homography:
        HomographyCalibrator.interactive_calibrate(source, output_json=args.config_homography)
    else:
        run_pipeline(
            video_source=source,
            config_zone=args.config_zone,
            config_homography=args.config_homography,
            output_video_path=args.output,
            model_type=args.model,
            num_poses=args.num_poses,
            enable_sound=(args.sound and not args.no_sound),
            show_radar=not args.no_radar,
            headless=args.headless
        )
