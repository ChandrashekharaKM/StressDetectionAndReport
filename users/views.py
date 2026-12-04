from datetime import time as dt_time
from functools import wraps
from pathlib import Path
import shutil
import threading
import uuid

import cv2
from django.conf import settings
from django.contrib import messages
from django.core.files.base import ContentFile
from django.core.files.storage import FileSystemStorage
from django.db import IntegrityError
from django.http import JsonResponse, StreamingHttpResponse
from django.shortcuts import redirect, render
from django.utils import timezone

from admins.reporting import load_email_env_config, record_person_detection
from ml_engine.face_identity import (
    FaceIdentityMatcher,
    average_embeddings,
    cosine_similarity,
    parse_embedding_json,
)
from ml_engine.model_pipeline import EmotionStressInferenceEngine
from streaming.camera_stream import (
    StreamConfig,
    _open_capture,
    get_stream_status,
    mjpeg_stream_generator,
    parse_camera_source,
    stop_stream,
)
from streaming.eod_scheduler import get_scheduler_status, is_within_time_window
from .models import (
    AdminActionLog,
    CameraSourceConfig,
    CaptureScheduleConfig,
    EmployeeFaceSample,
    EmployeeProfile,
    UserImagePredictinModel,
)
from .utility.GetImageStressDetection import ImageExpressionDetect
from .utility.MyClassifier import KNNclassifier

TOTAL_VERIFICATION_STEPS = 5
_SCAN_LOCK = threading.Lock()
_PENDING_SCANS = {}


def admin_required(view_func):
    @wraps(view_func)
    def _wrapped(request, *args, **kwargs):
        if not request.session.get("admin_logged_in"):
            if request.path.startswith("/api/"):
                return JsonResponse({"error": "Admin authentication required"}, status=401)
            return redirect("AdminLogin")
        return view_func(request, *args, **kwargs)

    return _wrapped


def _load_enrolled_profiles():
    """Fetch APPROVED EmployeeProfiles with face embeddings for live who-is-who matching."""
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
    return profiles


def EmployeeRegister(request):
    """Public employee self-registration page with 0-100% Aadhaar/Android-style face scan."""
    scan_token = uuid.uuid4().hex
    with _SCAN_LOCK:
        _PENDING_SCANS[scan_token] = {"steps": []}
    return render(
        request,
        "EmployeeRegister.html",
        {
            "scan_token": scan_token,
            "total_steps": TOTAL_VERIFICATION_STEPS,
        },
    )


def verify_employee_face_step(request):
    """Capture & verify one step (20% each up to 100%) of an employee's live biometric scan."""
    if request.method != "POST":
        return JsonResponse({"error": "POST required"}, status=405)

    scan_token = (request.POST.get("scan_token") or "").strip()
    step_label = (request.POST.get("step_label") or "Face Verification").strip()[:64]
    use_server_cam = request.POST.get("use_server_cam") == "1"

    if not scan_token:
        return JsonResponse({"error": "Missing scan session token."}, status=400)

    raw_bytes = None
    if "frame" in request.FILES:
        raw_bytes = request.FILES["frame"].read()
    elif use_server_cam:
        cap = _open_capture(0, "webcam")
        try:
            ok, frame = cap.read()
            if ok and frame is not None:
                ok_enc, buf = cv2.imencode(".jpg", frame)
                if ok_enc:
                    raw_bytes = buf.tobytes()
        finally:
            cap.release()

    if not raw_bytes:
        return JsonResponse({"error": "No camera frame received. Please enable camera."}, status=400)

    engine = EmotionStressInferenceEngine.get_instance()
    check = engine.verify_single_face_bytes(raw_bytes)
    if not check["ok"]:
        return JsonResponse({"ok": False, "error": check["error"]}, status=400)

    emb = check["embedding"]

    with _SCAN_LOCK:
        state = _PENDING_SCANS.setdefault(scan_token, {"steps": []})
        steps = state["steps"]
        if len(steps) >= TOTAL_VERIFICATION_STEPS:
            return JsonResponse(
                {
                    "ok": True,
                    "captured_count": len(steps),
                    "progress": 100,
                    "verified_100": True,
                    "match_score": 1.0,
                }
            )

        match_score = 1.0
        if steps:
            anchor_emb = steps[0]["embedding"]
            match_score = round(cosine_similarity(emb, anchor_emb), 3)
            if match_score < 0.55:
                return JsonResponse(
                    {
                        "ok": False,
                        "error": (
                            f"Face mismatch during scan (similarity {match_score * 100:.0f}%). "
                            "Keep the same person centered in front of the camera."
                        ),
                    },
                    status=400,
                )

        step_num = len(steps) + 1
        pending_dir = Path(settings.MEDIA_ROOT) / "employees" / "pending" / scan_token
        pending_dir.mkdir(parents=True, exist_ok=True)
        img_path = pending_dir / f"step_{step_num}.jpg"
        img_path.write_bytes(raw_bytes)

        steps.append(
            {
                "step_num": step_num,
                "step_label": step_label,
                "embedding": emb,
                "match_score": match_score,
                "image_path": str(img_path),
            }
        )
        captured_count = len(steps)

    progress = min(100, int((captured_count / TOTAL_VERIFICATION_STEPS) * 100))
    return JsonResponse(
        {
            "ok": True,
            "captured_count": captured_count,
            "total_steps": TOTAL_VERIFICATION_STEPS,
            "progress": progress,
            "match_score": match_score,
            "step_label": step_label,
            "verified_100": captured_count >= TOTAL_VERIFICATION_STEPS,
        }
    )


def EmployeeRegisterSubmit(request):
    """Finalize 100%-verified employee self-registration and show only the Welcome Aboard screen."""
    if request.method != "POST":
        return redirect("EmployeeRegister")

    emp_id = (request.POST.get("employee_id") or "").strip()[:64]
    full_name = (request.POST.get("full_name") or "").strip()[:120]
    email = (request.POST.get("email") or "").strip().lower()
    phone = (request.POST.get("phone") or "").strip()[:32]
    department = (request.POST.get("department") or "Engineering").strip()[:100]
    designation = (request.POST.get("designation") or "IT Professional").strip()[:100]
    scan_token = (request.POST.get("scan_token") or "").strip()

    def _error_back(err_msg: str):
        messages.error(request, err_msg)
        return render(
            request,
            "EmployeeRegister.html",
            {
                "scan_token": scan_token or uuid.uuid4().hex,
                "total_steps": TOTAL_VERIFICATION_STEPS,
                "form_data": request.POST,
            },
        )

    if not emp_id or not full_name or not email:
        return _error_back("Employee ID, Full Name, and Email are all required.")

    if EmployeeProfile.objects.filter(employee_id=emp_id).exists():
        return _error_back(f"Employee ID '{emp_id}' is already registered.")

    if EmployeeProfile.objects.filter(email__iexact=email).exists():
        return _error_back(f"Email '{email}' is already registered.")

    with _SCAN_LOCK:
        scan_state = _PENDING_SCANS.get(scan_token)
        steps = list(scan_state["steps"]) if scan_state else []

    if len(steps) < TOTAL_VERIFICATION_STEPS:
        return _error_back(
            f"Please complete 100% live face verification ({len(steps)}/{TOTAL_VERIFICATION_STEPS} completed)."
        )

    centroid = average_embeddings([s["embedding"] for s in steps])
    avg_match = round(
        sum(float(s["match_score"]) for s in steps) / max(1, len(steps)),
        3,
    )

    try:
        profile = EmployeeProfile.objects.create(
            employee_id=emp_id,
            full_name=full_name,
            email=email,
            phone=phone,
            department=department,
            designation=designation,
            face_embedding=json_dumps(centroid),
            verification_score=avg_match,
            approval_status=EmployeeProfile.STATUS_PENDING,
            registration_source="self",
            is_enrolled=False,
        )
    except IntegrityError:
        return _error_back("Employee ID or Email already exists.")

    for idx, step in enumerate(steps, start=1):
        img_bytes = Path(step["image_path"]).read_bytes()
        filename = f"{emp_id}_verify_{idx}.jpg"
        sample = EmployeeFaceSample(
            person=profile,
            step_label=step["step_label"],
            match_score=step["match_score"],
        )
        sample.image.save(filename, ContentFile(img_bytes), save=True)
        if idx == 1:
            profile.face_image.save(f"{emp_id}_primary.jpg", ContentFile(img_bytes), save=True)

    # Clean up pending scan temp files & state
    with _SCAN_LOCK:
        _PENDING_SCANS.pop(scan_token, None)
    pending_dir = Path(settings.MEDIA_ROOT) / "employees" / "pending" / scan_token
    shutil.rmtree(pending_dir, ignore_errors=True)

    AdminActionLog.objects.create(
        action_type="SELF_REGISTER",
        target_person=profile,
        recipient=profile.employee_id,
        subject=f"New Self-Registration Pending Approval: {profile.full_name}",
        message_body=f"100% Biometric Scan Verified ({avg_match * 100:.1f}% consistency), {len(steps)} photos saved.",
        delivery_status="Pending Admin Approval",
        performed_by=profile.employee_id,
    )

    return render(
        request,
        "EmployeeWelcome.html",
        {
            "full_name": profile.full_name,
            "employee_id": profile.employee_id,
            "email": profile.email,
            "photos_count": len(steps),
            "verification_pct": round(avg_match * 100, 1),
        },
    )


def json_dumps(data):
    import json

    return json.dumps(data)


def UserRegisterActions(request):
    return redirect("EmployeeRegister")


def UserLoginCheck(request):
    return redirect("AdminLogin")


def UserHome(request):
    return redirect("AdminDashboard")


@admin_required
def UploadImageForm(request):
    data = UserImagePredictinModel.objects.all().order_by("-cdate")[:30]
    employees = EmployeeProfile.objects.filter(approval_status=EmployeeProfile.STATUS_APPROVED)
    return render(
        request,
        "users/UserImageUploadForm.html",
        {"data": data, "employees": employees},
    )


@admin_required
def UploadImageAction(request):
    if request.method != "POST" or "file" not in request.FILES:
        return redirect("UploadImageForm")

    image_file = request.FILES["file"]
    lower_name = image_file.name.lower()
    if not lower_name.endswith((".jpg", ".jpeg", ".png", ".bmp")):
        messages.error(request, "Please upload a valid JPG, PNG, or BMP image.")
        return redirect("UploadImageForm")

    selected_emp = (request.POST.get("employee_id") or "AUTO").strip()

    fs = FileSystemStorage()
    filename = fs.save(image_file.name, image_file)
    uploaded_file_url = fs.url(filename)

    matcher = None
    if selected_emp == "AUTO":
        matcher = FaceIdentityMatcher()
        matcher.load_profiles(_load_enrolled_profiles())

    detector = ImageExpressionDetect()
    details = detector.getExpressionDetails(filename, identity_matcher=matcher)

    if selected_emp == "AUTO":
        identified_id = details.get("employee_id") or "PERSON-01"
        emp_obj = EmployeeProfile.objects.filter(employee_id=identified_id).first()
        full_name = emp_obj.full_name if emp_obj else (details.get("full_name") or identified_id)
    else:
        identified_id = selected_emp
        emp_obj = EmployeeProfile.objects.filter(employee_id=selected_emp).first()
        full_name = emp_obj.full_name if emp_obj else selected_emp
        details["employee_id"] = identified_id
        details["full_name"] = full_name
        details["is_enrolled"] = bool(emp_obj and emp_obj.approval_status == EmployeeProfile.STATUS_APPROVED)

    emotion_summary = (
        f"{details['emotion']} ({details['confidence'] * 100:.1f}%) - {details['stress_level']}"
    )

    UserImagePredictinModel.objects.create(
        username=full_name,
        email=emp_obj.email if emp_obj else "",
        loginid=identified_id,
        filename=filename,
        emotions=emotion_summary,
        file=uploaded_file_url,
    )
    record_person_detection(
        {
            "camera_id": "IMAGE-UPLOAD",
            "employee_id": identified_id,
            "full_name": full_name,
            "source_type": "image",
            "dominant_emotion": details.get("emotion") or "neutral",
            "stress_category": details.get("stress_level") or "Low / No Stress (Normal)",
            "confidence_score": float(details.get("confidence", 0.0)),
            "is_alert_triggered": False,
            "sustained_seconds": 0.0,
        }
    )

    match_note = ""
    if selected_emp == "AUTO":
        if details.get("is_enrolled"):
            match_note = f" (Face Matched: {float(details.get('match_score', 0.0)) * 100:.0f}%)"
        else:
            match_note = " (Unregistered face)"

    messages.success(request, f"Identified: {full_name} [{identified_id}]{match_note} — {emotion_summary}")
    data = UserImagePredictinModel.objects.all().order_by("-cdate")[:30]
    employees = EmployeeProfile.objects.filter(approval_status=EmployeeProfile.STATUS_APPROVED)
    return render(
        request,
        "users/UserImageUploadForm.html",
        {"data": data, "employees": employees, "latest_result": details},
    )


@admin_required
def UserEmotionsDetect(request):
    imgname = request.GET.get("imgname")
    latest_result = None
    if imgname:
        matcher = FaceIdentityMatcher()
        matcher.load_profiles(_load_enrolled_profiles())
        detector = ImageExpressionDetect()
        latest_result = detector.getExpressionDetails(imgname, identity_matcher=matcher)
        messages.success(
            request,
            f"{latest_result.get('full_name', 'Person')} ({imgname}): {latest_result['emotion']} "
            f"({latest_result['confidence'] * 100:.1f}%) - {latest_result['stress_level']}",
        )
    data = UserImagePredictinModel.objects.all().order_by("-cdate")[:30]
    employees = EmployeeProfile.objects.filter(approval_status=EmployeeProfile.STATUS_APPROVED)
    return render(
        request,
        "users/UserImageUploadForm.html",
        {"data": data, "employees": employees, "latest_result": latest_result},
    )


@admin_required
def live_monitoring(request):
    """Render the live laptop webcam & CCTV stress monitoring workspace."""
    sd_cfg = getattr(settings, "STRESS_DETECTION", {})
    sources = CameraSourceConfig.objects.filter(is_active=True)
    employees = EmployeeProfile.objects.all()
    schedule, _ = CaptureScheduleConfig.objects.get_or_create(
        id=1,
        defaults={"name": "End-of-Day Capture Schedule"},
    )
    env_cfg = load_email_env_config()
    context = {
        "today_str": timezone.localdate().isoformat(),
        "sources": sources,
        "employees": employees,
        "schedule": schedule,
        "scheduler_status": get_scheduler_status(),
        "confidence_threshold": sd_cfg.get("CONFIDENCE_THRESHOLD", 0.45),
        "smoothing_window": sd_cfg.get("SMOOTHING_WINDOW", 15),
        "alert_duration": sd_cfg.get("ALERT_DURATION_SECONDS", 8.0),
        "log_interval": sd_cfg.get("LOG_INTERVAL_SECONDS", 5.0),
        "env_ceo_email": env_cfg["ceo_email"],
        "env_admin_email": env_cfg["admin_email"],
        "env_signature": env_cfg["signature"],
        "env_smtp_configured": env_cfg["configured"],
    }
    return render(request, "users/UserLiveHome.html", context)


def _parse_hhmm(raw: str, fallback: dt_time) -> dt_time:
    try:
        parts = [int(p) for p in (raw or "").strip().split(":")]
        if len(parts) >= 2:
            return dt_time(parts[0], parts[1])
    except Exception:
        pass
    return fallback


@admin_required
def save_capture_schedule_api(request):
    if request.method != "POST":
        return JsonResponse({"error": "POST required"}, status=405)

    schedule, _ = CaptureScheduleConfig.objects.get_or_create(
        id=1,
        defaults={"name": "End-of-Day Capture Schedule"},
    )
    mode = (request.POST.get("schedule_mode") or schedule.schedule_mode).strip()
    if mode not in {CaptureScheduleConfig.MODE_ALWAYS, CaptureScheduleConfig.MODE_SCHEDULED}:
        mode = CaptureScheduleConfig.MODE_SCHEDULED

    source_type = (request.POST.get("source_type") or schedule.source_type).strip()
    stream_url = (request.POST.get("stream_url") or schedule.stream_url).strip()
    camera_id = (request.POST.get("camera_id") or schedule.camera_id).strip()[:64]

    try:
        _, norm_type = parse_camera_source(stream_url, source_type)
    except ValueError as exc:
        return JsonResponse({"error": str(exc)}, status=400)

    schedule.schedule_mode = mode
    schedule.start_time = _parse_hhmm(request.POST.get("start_time", ""), schedule.start_time)
    schedule.end_time = _parse_hhmm(request.POST.get("end_time", ""), schedule.end_time)
    schedule.source_type = norm_type
    schedule.stream_url = stream_url[:500]
    schedule.camera_id = camera_id or "CAM-EOD"
    schedule.auto_capture_enabled = request.POST.get("auto_capture_enabled") in {"1", "true", "on"}
    schedule.auto_send_ceo = request.POST.get("auto_send_ceo") in {"1", "true", "on"}
    schedule.ceo_email = (request.POST.get("ceo_email") or schedule.ceo_email).strip()
    schedule.auto_ceo_report_time = _parse_hhmm(
        request.POST.get("auto_ceo_report_time", ""), schedule.auto_ceo_report_time
    )
    schedule.save()

    AdminActionLog.objects.create(
        action_type="SAVE_SCHEDULE",
        recipient=f"{schedule.start_time.strftime('%H:%M')} - {schedule.end_time.strftime('%H:%M')}",
        subject=f"Updated EOD Schedule ({schedule.schedule_mode})",
        message_body=(
            f"Auto-Capture: {schedule.auto_capture_enabled}, "
            f"Auto-CEO: {schedule.auto_send_ceo} ({schedule.auto_ceo_report_time.strftime('%H:%M')})"
        ),
        delivery_status="Saved",
        performed_by=request.session.get("admin_user", "admin"),
    )

    now_t = timezone.localtime().time()
    in_window = (
        schedule.schedule_mode == CaptureScheduleConfig.MODE_ALWAYS
        or is_within_time_window(now_t, schedule.start_time, schedule.end_time)
    )
    return JsonResponse(
        {
            "ok": True,
            "schedule_mode": schedule.schedule_mode,
            "start_time": schedule.start_time.strftime("%H:%M"),
            "end_time": schedule.end_time.strftime("%H:%M"),
            "auto_capture_enabled": schedule.auto_capture_enabled,
            "auto_send_ceo": schedule.auto_send_ceo,
            "auto_ceo_report_time": schedule.auto_ceo_report_time.strftime("%H:%M"),
            "in_window_now": in_window,
            "scheduler_status": get_scheduler_status(),
        }
    )


@admin_required
def schedule_status_api(request):
    schedule = CaptureScheduleConfig.objects.first()
    now_local = timezone.localtime()
    if schedule is None:
        return JsonResponse(
            {
                "configured": False,
                "in_window_now": False,
                "server_time": now_local.strftime("%H:%M:%S"),
                "scheduler_status": get_scheduler_status(),
            }
        )
    in_window = (
        schedule.schedule_mode == CaptureScheduleConfig.MODE_ALWAYS
        or is_within_time_window(now_local.time(), schedule.start_time, schedule.end_time)
    )
    return JsonResponse(
        {
            "configured": True,
            "schedule_mode": schedule.schedule_mode,
            "start_time": schedule.start_time.strftime("%H:%M"),
            "end_time": schedule.end_time.strftime("%H:%M"),
            "auto_capture_enabled": schedule.auto_capture_enabled,
            "auto_send_ceo": schedule.auto_send_ceo,
            "auto_ceo_report_time": schedule.auto_ceo_report_time.strftime("%H:%M"),
            "in_window_now": in_window,
            "server_time": now_local.strftime("%H:%M:%S"),
            "scheduler_status": get_scheduler_status(),
        }
    )


@admin_required
def UserLiveCameDetect(request):
    return live_monitoring(request)


@admin_required
def UserKerasModel(request):
    return live_monitoring(request)


def _float_param(request, key: str, default: float, min_val: float, max_val: float) -> float:
    try:
        val = float(request.GET.get(key, default))
        return max(min_val, min(max_val, val))
    except (TypeError, ValueError):
        return default


def _int_param(request, key: str, default: int, min_val: int, max_val: int) -> int:
    try:
        val = int(request.GET.get(key, default))
        return max(min_val, min(max_val, val))
    except (TypeError, ValueError):
        return default


@admin_required
def video_feed(request):
    sd_cfg = getattr(settings, "STRESS_DETECTION", {})
    config = StreamConfig(
        stream_id=request.GET.get("stream_id", "default")[:64],
        source_type=request.GET.get("source_type", "webcam"),
        source=request.GET.get("source", "0"),
        camera_id=request.GET.get("camera_id", "CAM-01")[:64],
        employee_id=request.GET.get("employee_id", "")[:64],
        confidence_threshold=_float_param(
            request,
            "confidence_threshold",
            float(sd_cfg.get("CONFIDENCE_THRESHOLD", 0.45)),
            0.1,
            0.95,
        ),
        window_size=_int_param(
            request,
            "window_size",
            int(sd_cfg.get("SMOOTHING_WINDOW", 15)),
            3,
            60,
        ),
        alert_duration_seconds=_float_param(
            request,
            "alert_duration",
            float(sd_cfg.get("ALERT_DURATION_SECONDS", 8.0)),
            2.0,
            120.0,
        ),
        log_interval_seconds=float(sd_cfg.get("LOG_INTERVAL_SECONDS", 5.0)),
    )
    response = StreamingHttpResponse(
        mjpeg_stream_generator(
            config,
            log_callback=record_person_detection,
            profiles_loader=_load_enrolled_profiles,
        ),
        content_type="multipart/x-mixed-replace; boundary=frame",
    )
    response["Cache-Control"] = "no-cache, no-store, must-revalidate"
    return response


@admin_required
def stop_video_feed(request):
    stream_id = request.GET.get("stream_id") or request.POST.get("stream_id") or "default"
    stop_stream(stream_id[:64])
    return JsonResponse({"stopped": True, "stream_id": stream_id})


@admin_required
def stream_status_api(request):
    stream_id = request.GET.get("stream_id", "default")[:64]
    return JsonResponse(get_stream_status(stream_id))


@admin_required
def save_camera_source(request):
    if request.method != "POST":
        return JsonResponse({"error": "POST required"}, status=405)

    name = (request.POST.get("name") or "").strip()
    source_type = (request.POST.get("source_type") or "webcam").strip()
    stream_url = (request.POST.get("stream_url") or "0").strip()
    camera_id = (request.POST.get("camera_id") or "CAM-01").strip()

    if not name:
        return JsonResponse({"error": "Preset name is required."}, status=400)

    try:
        _, norm_type = parse_camera_source(stream_url, source_type)
    except ValueError as exc:
        return JsonResponse({"error": str(exc)}, status=400)

    obj = CameraSourceConfig.objects.create(
        name=name[:120],
        source_type=norm_type,
        stream_url=stream_url[:500],
        camera_id=camera_id[:64],
    )
    return JsonResponse(
        {
            "id": obj.id,
            "name": obj.name,
            "source_type": obj.source_type,
            "stream_url": obj.stream_url,
            "camera_id": obj.camera_id,
        },
        status=201,
    )


@admin_required
def UserKnnResults(request):
    obj = KNNclassifier()
    df, accuracy, classificationerror, sensitivity, Specificity, fsp, precision = obj.getKnnResults()
    df.rename(
        columns={
            "Target": "Target",
            "ECG(mV)": "Time pressure",
            "EMG(mV)": "Interruption",
            "Foot GSR(mV)": "Stress",
            "Hand GSR(mV)": "Physical Demand",
            "HR(bpm)": "Performance",
            "RESP(mV)": "Frustration",
        },
        inplace=True,
    )
    data = df.to_html()
    return render(
        request,
        "admins/AdminKnnResults.html",
        {
            "data": data,
            "accuracy": accuracy,
            "classificationerror": classificationerror,
            "sensitivity": sensitivity,
            "Specificity": Specificity,
            "fsp": fsp,
            "precision": precision,
        },
    )
