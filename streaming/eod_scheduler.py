"""Background End-of-Day (EOD) scheduled capture and automated CEO report runner."""
from datetime import time as dt_time
import threading
import time
from typing import Any, Dict, Optional

from django.conf import settings
from django.db import close_old_connections
from django.utils import timezone

_SCHEDULER_LOCK = threading.Lock()
_SCHEDULER_STARTED = False
_SCHEDULER_STATUS: Dict[str, Any] = {
    "running": False,
    "capturing": False,
    "state_label": "Idle",
    "last_checked": None,
}


def is_within_time_window(now_t: dt_time, start_t: dt_time, end_t: dt_time) -> bool:
    """Return True if `now_t` lies inside [start_t, end_t], supporting overnight spans."""
    if start_t <= end_t:
        return start_t <= now_t <= end_t
    return now_t >= start_t or now_t <= end_t


def get_scheduler_status() -> Dict[str, Any]:
    with _SCHEDULER_LOCK:
        return dict(_SCHEDULER_STATUS)


def _set_scheduler_status(**kwargs: Any) -> None:
    with _SCHEDULER_LOCK:
        _SCHEDULER_STATUS.update(kwargs)


def _scheduler_loop() -> None:
    from admins.reporting import record_person_detection, send_ceo_report
    from ml_engine.face_identity import FaceIdentityMatcher, parse_embedding_json
    from ml_engine.model_pipeline import EmotionStressInferenceEngine
    from ml_engine.stress_mapping import TemporalStressSmoother
    from streaming.camera_stream import (
        _open_capture,
        has_active_webcam_stream,
        parse_camera_source,
    )
    from users.models import CaptureScheduleConfig, EmployeeProfile

    cap = None
    active_source_key: Optional[str] = None
    identity_matcher = FaceIdentityMatcher()
    person_smoothers: Dict[str, TemporalStressSmoother] = {}
    last_log_by_person: Dict[str, float] = {}
    last_profile_sync = 0.0

    def _release_cap():
        nonlocal cap, active_source_key
        if cap is not None:
            try:
                cap.release()
            except Exception:
                pass
            cap = None
            active_source_key = None

    while True:
        try:
            close_old_connections()
            cfg = CaptureScheduleConfig.objects.first()
            now_local = timezone.localtime()
            now_t = now_local.time()
            today = now_local.date()

            if cfg is None:
                _release_cap()
                _set_scheduler_status(
                    running=True,
                    capturing=False,
                    state_label="No schedule configured",
                    last_checked=now_local.strftime("%H:%M:%S"),
                )
                time.sleep(10)
                continue

            # 1. Automated CEO EOD report dispatch check
            if (
                cfg.auto_send_ceo
                and cfg.last_ceo_sent_date != today
                and now_t >= cfg.auto_ceo_report_time
            ):
                try:
                    send_ceo_report(
                        ceo_email=cfg.ceo_email or "ceo@company.com",
                        target_date=today,
                        custom_note=f"Automated End-of-Day scheduled report ({cfg.auto_ceo_report_time.strftime('%H:%M')}).",
                        performed_by="eod-scheduler",
                    )
                    cfg.last_ceo_sent_date = today
                    cfg.save(update_fields=["last_ceo_sent_date"])
                except Exception as exc:
                    print(f"[EOD-CEO] Error dispatching scheduled CEO report: {exc}")

            # 2. Scheduled Capture Window check
            in_window = (
                cfg.schedule_mode == CaptureScheduleConfig.MODE_ALWAYS
                or is_within_time_window(now_t, cfg.start_time, cfg.end_time)
            )
            should_capture = bool(cfg.auto_capture_enabled and in_window)

            if not should_capture:
                _release_cap()
                label = (
                    "Auto-capture disabled"
                    if not cfg.auto_capture_enabled
                    else f"Waiting for scheduled window ({cfg.start_time.strftime('%H:%M')} - {cfg.end_time.strftime('%H:%M')})"
                )
                _set_scheduler_status(
                    running=True,
                    capturing=False,
                    state_label=label,
                    last_checked=now_local.strftime("%H:%M:%S"),
                )
                time.sleep(5)
                continue

            # Avoid hardware contention if Admin already has the webcam open in Live Monitor
            if cfg.source_type == "webcam" and has_active_webcam_stream():
                _release_cap()
                _set_scheduler_status(
                    running=True,
                    capturing=True,
                    state_label="Active via Live Monitor stream",
                    last_checked=now_local.strftime("%H:%M:%S"),
                )
                time.sleep(3)
                continue

            cv_target, norm_type = parse_camera_source(cfg.stream_url, cfg.source_type)
            source_key = f"{norm_type}:{cv_target}"
            if cap is None or active_source_key != source_key or not cap.isOpened():
                _release_cap()
                cap = _open_capture(cv_target, norm_type)
                active_source_key = source_key

            if cap is None or not cap.isOpened():
                _set_scheduler_status(
                    running=True,
                    capturing=False,
                    state_label=f"Scheduled window active, waiting for {norm_type} ({cfg.stream_url})",
                    last_checked=now_local.strftime("%H:%M:%S"),
                )
                time.sleep(5)
                continue

            ok, frame = cap.read()
            if not ok or frame is None:
                _release_cap()
                time.sleep(2)
                continue

            mono = time.monotonic()
            if (mono - last_profile_sync) >= 15.0:
                last_profile_sync = mono
                profiles = []
                for p in EmployeeProfile.objects.filter(
                    approval_status=EmployeeProfile.STATUS_APPROVED
                ).exclude(face_embedding=""):
                    emb = parse_embedding_json(p.face_embedding)
                    if emb:
                        profiles.append(
                            {
                                "employee_id": p.employee_id,
                                "full_name": p.full_name,
                                "email": p.email,
                                "embedding": emb,
                            }
                        )
                identity_matcher.load_profiles(profiles)

            sd_cfg = getattr(settings, "STRESS_DETECTION", {})
            conf_thresh = float(sd_cfg.get("CONFIDENCE_THRESHOLD", 0.45))
            win_size = int(sd_cfg.get("SMOOTHING_WINDOW", 15))
            alert_dur = float(sd_cfg.get("ALERT_DURATION_SECONDS", 8.0))
            log_interval = float(sd_cfg.get("LOG_INTERVAL_SECONDS", 5.0))

            engine = EmotionStressInferenceEngine.get_instance()
            _, result = engine.analyze_frame(
                frame,
                draw=False,
                identity_matcher=identity_matcher,
                person_smoothers=person_smoothers,
                smoother_factory=lambda: TemporalStressSmoother(
                    window_size=win_size,
                    confidence_threshold=conf_thresh,
                    alert_duration_seconds=alert_dur,
                ),
            )

            for det in result.get("detections", []):
                emp_id = det["employee_id"]
                if det.get("above_threshold") and (mono - last_log_by_person.get(emp_id, 0.0)) >= log_interval:
                    last_log_by_person[emp_id] = mono
                    record_person_detection(
                        {
                            "camera_id": cfg.camera_id,
                            "employee_id": emp_id,
                            "full_name": det.get("full_name", emp_id),
                            "source_type": norm_type,
                            "dominant_emotion": det["emotion"],
                            "stress_category": det["stress_level"],
                            "confidence_score": float(det["confidence"]),
                            "is_alert_triggered": bool(det["alert_triggered"]),
                            "sustained_seconds": float(det["sustained_high_stress_seconds"]),
                        }
                    )

            _set_scheduler_status(
                running=True,
                capturing=True,
                state_label=f"Scheduled EOD Capturing ({cfg.start_time.strftime('%H:%M')} - {cfg.end_time.strftime('%H:%M')})",
                last_checked=now_local.strftime("%H:%M:%S"),
            )
            time.sleep(1.0)
        except Exception as exc:
            _set_scheduler_status(
                running=True,
                capturing=False,
                state_label=f"Scheduler note: {exc}",
                last_checked=timezone.localtime().strftime("%H:%M:%S"),
            )
            time.sleep(5)
        finally:
            close_old_connections()


def start_eod_scheduler() -> None:
    global _SCHEDULER_STARTED
    with _SCHEDULER_LOCK:
        if _SCHEDULER_STARTED:
            return
        _SCHEDULER_STARTED = True
    threading.Thread(target=_scheduler_loop, daemon=True, name="eod-capture-scheduler").start()
