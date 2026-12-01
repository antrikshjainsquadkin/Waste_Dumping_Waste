"""Command-line entry point for Waste_dumping_v2.

Provides terminal workflow for source selection, zone monitoring,
live console reporting, and evidence recording.
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] [%(levelname)s] [%(name)s]: %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("WasteDumpingV2")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Waste Detection & Face Recognition V2 — Open-Ground & Bin Disposal System",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--menu",
        action="store_true",
        help="Launch interactive terminal operator menu",
    )
    parser.add_argument(
        "--source",
        type=str,
        default=None,
        help="Video source: webcam index ('0', '1'), path to video file (.mp4, .avi), or RTSP URL",
    )
    parser.add_argument(
        "--config",
        type=str,
        default=str(PROJECT_ROOT / "config" / "settings.yaml"),
        help="Path to settings.yaml",
    )
    parser.add_argument(
        "--zones",
        type=str,
        default=str(PROJECT_ROOT / "config" / "zones.yaml"),
        help="Path to zones.yaml",
    )
    parser.add_argument(
        "--no-preview",
        action="store_true",
        help="Disable OpenCV GUI preview window (recommended for headless or background execution)",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=None,
        help="Optional maximum number of frames to process before exiting",
    )
    parser.add_argument(
        "--diagnostic",
        action="store_true",
        help="Enable bounded candidate-level live diagnostic trace in an isolated validation directory",
    )
    parser.add_argument(
        "--diagnostic-dir",
        type=str,
        default=None,
        help="Custom output directory for --diagnostic (defaults to validation/live_webcam_diag_<timestamp>)",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    # Launch interactive operator menu when no explicit source is passed, or --menu requested
    if args.source is None or args.menu:
        from app.ui.operator_menu import OperatorMenu

        menu = OperatorMenu(
            settings_path=args.config,
            zones_path=args.zones,
        )
        menu.run_menu_loop()
        return 0

    from app.coordination.coordinator import ApplicationCoordinator

    print("=" * 75)
    print("      WASTE DETECTION & FACE RECOGNITION V2 ARCHITECTURE")
    print("=" * 75)
    print(f" Source:            {args.source}")
    print(f" Settings Config:   {args.config}")
    print(f" Zones Config:      {args.zones}")
    print(f" Preview Window:    {'Disabled (Headless)' if args.no_preview else 'Enabled'}")
    print("=" * 75)

    from app.capture.camera_service import SharedCameraService

    coordinator = ApplicationCoordinator(
        settings_path=args.config,
        zones_path=args.zones,
    )

    if args.diagnostic or args.diagnostic_dir:
        diag_path = Path(args.diagnostic_dir) if args.diagnostic_dir else (
            PROJECT_ROOT / "validation" / f"live_webcam_diag_{time.strftime('%Y%m%d_%H%M%S')}"
        )
        coordinator.enable_diagnostics(diag_path)
        print(f"[DIAGNOSTIC] Isolated output directory: {diag_path}")
        print("[STATUS] WAITING_FOR_DETECTOR_READY")

    is_live_source = not SharedCameraService.is_video_file_source(args.source)
    coordinator.prefer_non_blocking_models = (is_live_source and (not args.no_preview) and args.max_frames is None)
    if not coordinator.initialize(source_override=args.source):
        logger.error("Failed to initialize coordinator. Exiting.")
        return 1

    last_log_time = time.time()
    ready_announced = {"done": False}
    cv2 = None
    status_overlay = None
    if not args.no_preview:
        import cv2 as _cv2
        from app.ui.event_overlay import EventStatusOverlay

        cv2 = _cv2
        status_overlay = EventStatusOverlay(display_duration_seconds=12.0)

    def frame_callback(frame, persons, waste, events):
        nonlocal last_log_time
        if getattr(coordinator, "detectors_ready", True) and not ready_announced["done"]:
            ready_announced["done"] = True
            print("\n[STATUS] LIVE_DETECTION_READY — YOU MAY PERFORM THE THROW TEST\n")

        # Periodic console status log every 1.5 seconds
        if time.time() - last_log_time > 1.5:
            last_log_time = time.time()
            p_ids = [p.track_id for p in persons]
            w_ids = [w.track_id for w in waste]
            tel = coordinator.get_telemetry() if hasattr(coordinator, "get_telemetry") else {}
            print(
                f"[Frame {coordinator.frame_count:05d}] "
                f"FPS: {coordinator.processing_fps:.1f} (Cap: {tel.get('capture_fps', 0.0):.1f}) | "
                f"RAM: {tel.get('app_ram_mb', 0.0):.0f}MB | "
                f"Buf: {tel.get('buffer_memory_mb', 0.0):.1f}MB | "
                f"People: {len(persons)} {p_ids} | "
                f"Waste: {len(waste)} {w_ids} | "
                f"Events: {coordinator.total_events} | "
                f"CSV Records: {coordinator.storage.total_records}"
            )

        if events:
            for ev in events:
                print("\n" + "!" * 70)
                print(f" [LITTERING CONFIRMED] {ev.event_type.value}")
                print(f" Event ID:          {ev.event_id}")
                print(f" Responsible Person: {ev.person_track_id} ({ev.attribution_status.value})")
                print(f" Recognized Face:    {ev.recognized_person} ({ev.recognition_status.value})")
                print(f" Waste Track:        {ev.waste_track_id} ({ev.waste_category}, conf={ev.waste_confidence:.2f})")
                print(f" Zone:               {ev.ground_zone_id}")
                print("!" * 70 + "\n")

        if not args.no_preview:
            # 1. Draw bounding boxes on preview frame
            for p in persons:
                x1, y1, x2, y2 = p.bbox.to_xyxy_int()
                cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 0, 0), 2)
                cv2.putText(frame, p.track_id, (x1, max(20, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 2)

            for w in waste:
                x1, y1, x2, y2 = w.bbox.to_xyxy_int()
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 2)
                cv2.putText(frame, f"{w.track_id} ({w.class_name})", (x1, max(20, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)

            # 2. Draw dynamic event status overlay HUD
            status_overlay.draw(frame, new_events=events, tracked_persons=persons, tracked_waste=waste)
            if not getattr(coordinator, "detectors_ready", True):
                st = getattr(coordinator, "model_status", "MODELS_LOADING")
                banner = f"{st} (Live Preview Active)" if st == "MODEL_WARMUP" else f"WAITING_FOR_DETECTOR_READY ({st})"
                cv2.putText(
                    frame,
                    banner,
                    (12, frame.shape[0] - 16),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (0, 255, 255),
                    2,
                )
            elif args.diagnostic or args.diagnostic_dir:
                cv2.putText(
                    frame,
                    "LIVE_DETECTION_READY (Diagnostic Active)",
                    (12, frame.shape[0] - 16),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (0, 255, 0),
                    2,
                )

            cv2.imshow("Waste_dumping_v2 Live Monitor", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                coordinator.stop()


    try:
        coordinator.run(max_frames=args.max_frames, callback=frame_callback)
    except Exception as e:
        logger.exception("Runtime error in coordinator: %s", e)
        return 1
    finally:
        if not args.no_preview:
            cv2.destroyAllWindows()

    print("\n" + "=" * 75)
    print(f" Session Complete.")
    print(f" Total Frames Processed: {coordinator.frame_count}")
    print(f" Confirmed Events:       {coordinator.total_events}")
    print(f" Records Saved in CSV:   {coordinator.storage.total_records}")
    print("=" * 75)
    return 0


if __name__ == "__main__":
    sys.exit(main())
    