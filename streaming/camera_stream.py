"""OpenCV VideoCapture manager and MJPEG streamer for Laptop Webcam and CCTV feeds."""
from dataclasses import asdict, dataclass
import os
import threading
import time
from typing import Any, Callable, Dict, Generator, List, Optional, Tuple, Union
from urllib.parse import urlparse

import cv2
import numpy as np

from ml_engine.face_identity import FaceIdentityMatcher
from ml_engine.model_pipeline import EmotionStressInferenceEngine
from ml_engine.stress_mapping import STRESS_LOW, TemporalStressSmoother

LogCallback = Callable[[Dict[str, Any]], None]
ProfilesLoader = Callable[[], List[Dict[str, Any]]]


@dataclass
class StreamConfig:
    stream_id: str = "default"
    source_type: str = "webcam"          # "webcam" | "cctv"
    source: str = "0"                    # "0" for laptop webcam or rtsp:///http:// URL
    camera_id: str = "CAM-01"
    employee_id: str = ""                # optional manual override if single-person mode
    confidence_threshold: float = 0.45
    window_size: int = 15
    alert_duration_seconds: float = 8.0
    log_interval_seconds: float = 5.0
    max_fps: float = 15.0


_STATE_LOCK = threading.Lock()
_STREAM_STATUS: Dict[str, Dict[str, Any]] = {}
_LATEST_RAW_FRAMES: Dict[str, np.ndarray] = {}
_STOP_EVENTS: Dict[str, threading.Event] = {}


def parse_camera_source(source: str, source_type: str = "webcam") -> Tuple[Union[int, str], str]:
    """Validate and parse a camera input source into an OpenCV VideoCapture target."""
    raw = (source or "0").strip()
    if source_type == "webcam" or raw.isdigit():
        if not raw.isdigit():
            raise ValueError("Laptop webcam source must be a numeric device index (e.g., 0).")
        return int(raw), "webcam"

    parsed = urlparse(raw)
    if parsed.scheme.lower() in {"rtsp", "rtsps", "http", "https"} and parsed.netloc:
        return raw, "cctv"

    raise ValueError(
        "CCTV stream URL must start with rtsp://, rtsps://, http://, or https://."
    )


def _set_stream_status(stream_id: str, payload: Dict[str, Any]) -> None:
    with _STATE_LOCK:
        _STREAM_STATUS[stream_id] = dict(payload)


def get_stream_status(stream_id: str = "default") -> Dict[str, Any]:
    with _STATE_LOCK:
        if stream_id in _STREAM_STATUS:
            return dict(_STREAM_STATUS[stream_id])
    return {
        "stream_id": stream_id,
        "connected": False,
        "status_message": "Stream idle",
        "source_type": "webcam",
        "camera_id": "CAM-01",
        "employee_id": "",
        "face_detected": False,
        "faces_count": 0,
        "emotion": None,
        "stress_level": None,
        "confidence": 0.0,
        "sustained_high_stress_seconds": 0.0,
        "alert_triggered": False,
        "probabilities": {},
        "detections": [],
        "updated_at": time.time(),
    }


def get_latest_raw_frame(stream_id: str = "default") -> Optional[np.ndarray]:
    """Return the latest raw BGR frame for enrollment snapshots."""
    with _STATE_LOCK:
        frame = _LATEST_RAW_FRAMES.get(stream_id)
        return None if frame is None else frame.copy()


def _get_or_create_stop_event(stream_id: str) -> threading.Event:
    with _STATE_LOCK:
        old_ev = _STOP_EVENTS.get(stream_id)
        if old_ev is not None:
            old_ev.set()
        ev = threading.Event()
        _STOP_EVENTS[stream_id] = ev
        return ev


def stop_stream(stream_id: str = "default") -> None:
    with _STATE_LOCK:
        ev = _STOP_EVENTS.get(stream_id)
        if ev is not None:
            ev.set()
        if stream_id in _STREAM_STATUS:
            _STREAM_STATUS[stream_id]["connected"] = False
            _STREAM_STATUS[stream_id]["status_message"] = "Stream stopped by admin"
            _STREAM_STATUS[stream_id]["updated_at"] = time.time()


def has_active_webcam_stream() -> bool:
    """Return True if an interactive browser webcam stream is currently running."""
    with _STATE_LOCK:
        for sid, st in _STREAM_STATUS.items():
            ev = _STOP_EVENTS.get(sid)
            if (
                st.get("connected")
                and st.get("source_type") == "webcam"
                and (ev is None or not ev.is_set())
            ):
                return True
        return False


def _encode_jpeg(frame: np.ndarray, quality: int = 80) -> bytes:
    ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        raise RuntimeError("Failed to encode frame as JPEG")
    return buf.tobytes()


def _build_status_frame(title: str, subtitle: str) -> np.ndarray:
    canvas = np.zeros((480, 640, 3), dtype=np.uint8)
    canvas[:] = (22, 28, 38)
    cv2.rectangle(canvas, (24, 24), (616, 456), (56, 189, 248), 2)
    cv2.putText(
        canvas,
        title[:48],
        (48, 210),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.85,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        subtitle[:64],
        (48, 258),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (148, 163, 184),
        1,
        cv2.LINE_AA,
    )
    return canvas


def _open_capture(target: Union[int, str], source_type: str) -> cv2.VideoCapture:
    """Open webcam fast using DirectShow on Windows first, or RTSP/HTTP for CCTV."""
    if source_type == "webcam" and isinstance(target, int):
        if os.name == "nt" and hasattr(cv2, "CAP_DSHOW"):
            cap = cv2.VideoCapture(target, cv2.CAP_DSHOW)
            if cap.isOpened():
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
                return cap
            cap.release()
        cap = cv2.VideoCapture(target)
        return cap

    cap = cv2.VideoCapture(target)
    if hasattr(cv2, "CAP_PROP_BUFFERSIZE"):
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    return cap


def _mjpeg_chunk(jpeg_bytes: bytes) -> bytes:
    return b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpeg_bytes + b"\r\n"


def mjpeg_stream_generator(
    config: StreamConfig,
    log_callback: Optional[LogCallback] = None,
    profiles_loader: Optional[ProfilesLoader] = None,
) -> Generator[bytes, None, None]:
    """
    Yield MJPEG frames immediately (status frame first so browser renders instantly),
    then stream live annotated webcam/CCTV frames with per-person tracking & smoothing.
    """
    stop_event = _get_or_create_stop_event(config.stream_id)

    # Yield an immediate initialization frame so the browser <img> opens right away
    yield _mjpeg_chunk(
        _encode_jpeg(
            _build_status_frame(
                "Initializing Camera & AI Engine...",
                f"Connecting to {config.source_type}: {config.source}",
            )
        )
    )

    try:
        cv_target, norm_source_type = parse_camera_source(config.source, config.source_type)
    except ValueError as exc:
        err_bytes = _encode_jpeg(_build_status_frame("Invalid Camera Source", str(exc)))
        _set_stream_status(
            config.stream_id,
            {
                **asdict(config),
                "connected": False,
                "status_message": str(exc),
                "face_detected": False,
                "faces_count": 0,
                "detections": [],
                "updated_at": time.time(),
            },
        )
        yield _mjpeg_chunk(err_bytes)
        return

    engine = EmotionStressInferenceEngine.get_instance()
    engine._ensure_loaded()

    identity_matcher = FaceIdentityMatcher()
    if profiles_loader is not None:
        try:
            identity_matcher.load_profiles(profiles_loader())
        except Exception as exc:
            print(f"[IdentityLoader] Warning: {exc}")

    person_smoothers: Dict[str, TemporalStressSmoother] = {}
    last_log_by_person: Dict[str, float] = {}
    prev_alert_by_person: Dict[str, bool] = {}

    def make_smoother() -> TemporalStressSmoother:
        return TemporalStressSmoother(
            window_size=config.window_size,
            confidence_threshold=config.confidence_threshold,
            alert_duration_seconds=config.alert_duration_seconds,
        )

    cap = _open_capture(cv_target, norm_source_type)
    frame_interval = 1.0 / max(1.0, config.max_fps)
    last_profile_refresh = time.monotonic()

    try:
        if not cap.isOpened():
            msg = f"Cannot open {norm_source_type} source: {config.source}"
            _set_stream_status(
                config.stream_id,
                {
                    **asdict(config),
                    "source_type": norm_source_type,
                    "connected": False,
                    "status_message": msg,
                    "face_detected": False,
                    "faces_count": 0,
                    "stress_level": STRESS_LOW,
                    "detections": [],
                    "updated_at": time.time(),
                },
            )
            status_jpg = _encode_jpeg(_build_status_frame("Camera / CCTV Feed Unavailable", msg))
            while not stop_event.is_set():
                yield _mjpeg_chunk(status_jpg)
                time.sleep(1.0)
                cap.release()
                cap = _open_capture(cv_target, norm_source_type)
                if cap.isOpened():
                    break
            if stop_event.is_set():
                return

        reconnect_attempts = 0
        while not stop_event.is_set():
            loop_start = time.monotonic()
            ok, frame = cap.read()
            if not ok or frame is None:
                reconnect_attempts += 1
                msg = f"Waiting for frames from {norm_source_type} ({reconnect_attempts})"
                _set_stream_status(
                    config.stream_id,
                    {
                        **asdict(config),
                        "source_type": norm_source_type,
                        "connected": False,
                        "status_message": msg,
                        "face_detected": False,
                        "updated_at": time.time(),
                    },
                )
                yield _mjpeg_chunk(_encode_jpeg(_build_status_frame("Reconnecting Feed...", msg)))
                cap.release()
                time.sleep(1.0)
                cap = _open_capture(cv_target, norm_source_type)
                continue

            reconnect_attempts = 0
            with _STATE_LOCK:
                _LATEST_RAW_FRAMES[config.stream_id] = frame.copy()

            # Periodically refresh enrolled profiles so newly enrolled employees are recognized live
            if profiles_loader is not None and (loop_start - last_profile_refresh) >= 10.0:
                last_profile_refresh = loop_start
                try:
                    identity_matcher.load_profiles(profiles_loader())
                except Exception:
                    pass

            annotated, result = engine.analyze_frame(
                frame,
                draw=True,
                identity_matcher=identity_matcher,
                person_smoothers=person_smoothers,
                smoother_factory=make_smoother,
            )

            status_payload = {
                **asdict(config),
                "source_type": norm_source_type,
                "connected": True,
                "status_message": "Streaming live",
                **result,
                "updated_at": time.time(),
            }
            _set_stream_status(config.stream_id, status_payload)

            now_mono = time.monotonic()
            for det in result.get("detections", []):
                emp_id = det["employee_id"]
                alert_now = bool(det["alert_triggered"])
                alert_just_fired = alert_now and not prev_alert_by_person.get(emp_id, False)
                prev_alert_by_person[emp_id] = alert_now

                last_t = last_log_by_person.get(emp_id, 0.0)
                is_stable_subject = det.get("is_enrolled") or det.get("seen_frames", 1) >= 3
                if (
                    log_callback is not None
                    and is_stable_subject
                    and det.get("above_threshold", False)
                    and (alert_just_fired or (now_mono - last_t) >= config.log_interval_seconds)
                ):
                    last_log_by_person[emp_id] = now_mono
                    try:
                        log_callback(
                            {
                                "camera_id": config.camera_id,
                                "employee_id": emp_id,
                                "full_name": det.get("full_name", emp_id),
                                "source_type": norm_source_type,
                                "dominant_emotion": det["emotion"],
                                "stress_category": det["stress_level"],
                                "confidence_score": float(det["confidence"]),
                                "is_alert_triggered": alert_now,
                                "sustained_seconds": float(det["sustained_high_stress_seconds"]),
                            }
                        )
                    except Exception as exc:
                        print(f"[StressLogError] Failed to persist stress log: {exc}")

            yield _mjpeg_chunk(_encode_jpeg(annotated))

            elapsed = time.monotonic() - loop_start
            if elapsed < frame_interval:
                time.sleep(frame_interval - elapsed)
    finally:
        cap.release()
