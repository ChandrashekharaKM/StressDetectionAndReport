from datetime import date, datetime, time as dt_time
import json
from pathlib import Path

import cv2
from django.conf import settings
from django.contrib import messages
from django.contrib.auth import authenticate
from django.db import IntegrityError
from django.db.models import Avg, Count
from django.http import HttpResponse, JsonResponse
from django.shortcuts import redirect, render
from django.utils import timezone

from admins.reporting import (
    build_stress_excel_workbook,
    get_daily_report,
    get_monthly_report,
    get_time_window_logs,
    load_email_env_config,
    send_ceo_report,
    send_person_message,
)
from ml_engine.model_pipeline import EmotionStressInferenceEngine
from ml_engine.stress_mapping import (
    EMOTION_LABELS,
    STRESS_HIGH,
    STRESS_LOW,
    STRESS_MODERATE,
)
from streaming.camera_stream import get_latest_raw_frame
from users.models import (
    AdminActionLog,
    CameraSourceConfig,
    DailyPersonStressSummary,
    EmployeeFaceSample,
    EmployeeProfile,
    StressDetectionLog,
    UserImagePredictinModel,
    UserRegistrationModel,
)
from users.views import admin_required
from .utility.AlgorithmExecutions import KNNclassifier


def _parse_date(raw: str) -> date:
    if raw:
        try:
            return datetime.strptime(raw.strip(), "%Y-%m-%d").date()
        except ValueError:
            pass
    return timezone.localdate()


def _parse_month(raw: str):
    today = timezone.localdate()
    if raw:
        try:
            dt = datetime.strptime(raw.strip(), "%Y-%m")
            return dt.year, dt.month
        except ValueError:
            pass
    return today.year, today.month


def AdminLoginCheck(request):
    if request.method == "POST":
        usrid = (request.POST.get("loginid") or "").strip()
        pswd = (request.POST.get("pswd") or "").strip()

        is_valid = (usrid.lower() == "admin" and pswd.lower() == "admin")
        if not is_valid:
            user = authenticate(request, username=usrid, password=pswd)
            if user is not None and user.is_staff:
                is_valid = True

        if is_valid:
            request.session["admin_logged_in"] = True
            request.session["admin_user"] = usrid or "admin"
            return redirect("AdminDashboard")

        messages.error(request, "Invalid Administrator ID or Password.")
    return render(request, "AdminLogin.html", {})


@admin_required
def AdminHome(request):
    return redirect("AdminDashboard")


@admin_required
def ViewRegisteredUsers(request):
    data = UserRegistrationModel.objects.all()
    return render(request, "admins/RegisteredUsers.html", {"data": data})


@admin_required
def AdminActivaUsers(request):
    uid = request.GET.get("uid")
    if uid:
        UserRegistrationModel.objects.filter(id=uid).update(status="activated")
    data = UserRegistrationModel.objects.all()
    return render(request, "admins/RegisteredUsers.html", {"data": data})


@admin_required
def AdminStressDetected(request):
    data = UserImagePredictinModel.objects.all().order_by("-cdate")
    return render(request, "admins/AllUsersStressView.html", {"data": data})


@admin_required
def admin_analytics_dashboard(request):
    """Executive HR & Admin Dashboard: Today's report, alerts, who-is-who summaries, and actions."""
    today = timezone.localdate()
    daily = get_daily_report(today)
    monthly = get_monthly_report(today.year, today.month)
    actions = AdminActionLog.objects.select_related("target_person").all()[:15]
    alerts = StressDetectionLog.objects.filter(is_alert_triggered=True)[:10]
    employees = EmployeeProfile.objects.all()
    env_cfg = load_email_env_config()

    return render(
        request,
        "admins/AdminDashboard.html",
        {
            "today_str": today.isoformat(),
            "month_str": f"{today.year:04d}-{today.month:02d}",
            "daily": daily,
            "monthly": monthly,
            "actions": actions,
            "alerts": alerts,
            "employees_count": employees.count(),
            "enrolled_count": employees.filter(approval_status=EmployeeProfile.STATUS_APPROVED).count(),
            "pending_count": employees.filter(approval_status=EmployeeProfile.STATUS_PENDING).count(),
            "env_ceo_email": env_cfg["ceo_email"],
            "env_admin_email": env_cfg["admin_email"],
            "env_signature": env_cfg["signature"],
            "env_smtp_configured": env_cfg["configured"],
        },
    )


def _parse_hhmm_param(raw: str, fallback: dt_time) -> dt_time:
    if raw:
        try:
            parts = [int(p) for p in raw.strip().split(":")]
            if len(parts) >= 2:
                return dt_time(parts[0], parts[1])
        except Exception:
            pass
    return fallback


@admin_required
def admin_reports_view(request):
    """Daily, End-of-Day Time Window & Monthly Stress Reports + Action Center."""
    selected_date = _parse_date(request.GET.get("date", ""))
    year, month = _parse_month(request.GET.get("month", ""))
    start_raw = (request.GET.get("start_time") or "").strip()
    end_raw = (request.GET.get("end_time") or "").strip()

    start_t = _parse_hhmm_param(start_raw, dt_time(0, 0))
    end_t = _parse_hhmm_param(end_raw, dt_time(23, 59, 59))
    has_time_filter = bool(start_raw or end_raw)

    daily = get_daily_report(selected_date)
    time_window_report = (
        get_time_window_logs(selected_date, start_t, end_t)
        if has_time_filter
        else None
    )
    monthly = get_monthly_report(year, month)
    actions = AdminActionLog.objects.select_related("target_person").all()[:50]
    employees = EmployeeProfile.objects.all()
    env_cfg = load_email_env_config()

    return render(
        request,
        "admins/AdminReports.html",
        {
            "today_str": timezone.localdate().isoformat(),
            "selected_date": selected_date.isoformat(),
            "selected_month": f"{year:04d}-{month:02d}",
            "start_time": start_raw,
            "end_time": end_raw,
            "time_window_report": time_window_report,
            "daily": daily,
            "monthly": monthly,
            "actions": actions,
            "employees": employees,
            "env_ceo_email": env_cfg["ceo_email"],
            "env_admin_email": env_cfg["admin_email"],
            "env_signature": env_cfg["signature"],
            "env_smtp_configured": env_cfg["configured"],
        },
    )


@admin_required
def admin_persons_view(request):
    """Person Profiles, Pending Approvals, Captured Photo Galleries, and CRUD Management."""
    all_profiles = EmployeeProfile.objects.prefetch_related("face_samples").all()
    pending_profiles = [
        p for p in all_profiles if p.approval_status == EmployeeProfile.STATUS_PENDING
    ]
    env_cfg = load_email_env_config()
    return render(
        request,
        "admins/AdminPersons.html",
        {
            "employees": all_profiles,
            "pending_profiles": pending_profiles,
            "pending_count": len(pending_profiles),
            "today_str": timezone.localdate().isoformat(),
            "env_ceo_email": env_cfg["ceo_email"],
            "env_admin_email": env_cfg["admin_email"],
            "env_signature": env_cfg["signature"],
            "env_smtp_configured": env_cfg["configured"],
        },
    )


@admin_required
def enroll_person_api(request):
    """Admin creates/updates a person profile (auto-approved) with photo or live snapshot."""
    if request.method != "POST":
        return JsonResponse({"error": "POST required"}, status=405)

    emp_id = (request.POST.get("employee_id") or "").strip()[:64]
    full_name = (request.POST.get("full_name") or "").strip()[:120]
    email = (request.POST.get("email") or "").strip().lower()
    phone = (request.POST.get("phone") or "").strip()[:32]
    department = (request.POST.get("department") or "Engineering").strip()[:100]
    designation = (request.POST.get("designation") or "IT Professional").strip()[:100]
    stream_id = (request.POST.get("stream_id") or "").strip()

    if not emp_id or not full_name:
        return JsonResponse({"error": "Employee ID and Full Name are required."}, status=400)

    if email and EmployeeProfile.objects.filter(email__iexact=email).exclude(employee_id=emp_id).exists():
        return JsonResponse({"error": f"Email '{email}' is already assigned to another person."}, status=400)

    profile, _ = EmployeeProfile.objects.get_or_create(
        employee_id=emp_id,
        defaults={"full_name": full_name},
    )
    profile.full_name = full_name
    profile.email = email
    profile.phone = phone
    profile.department = department
    profile.designation = designation
    profile.approval_status = EmployeeProfile.STATUS_APPROVED
    profile.registration_source = "admin"
    profile.is_enrolled = True

    saved_image_path = None
    if "face_image" in request.FILES:
        photo = request.FILES["face_image"]
        profile.face_image.save(f"{emp_id}_{photo.name}", photo, save=False)
        saved_image_path = Path(settings.MEDIA_ROOT) / profile.face_image.name
    elif stream_id:
        frame = get_latest_raw_frame(stream_id)
        if frame is None:
            return JsonResponse(
                {"error": "No live camera frame available to capture. Start monitoring first."},
                status=400,
            )
        emp_dir = Path(settings.MEDIA_ROOT) / "employees"
        emp_dir.mkdir(parents=True, exist_ok=True)
        rel_name = f"employees/{emp_id}_snapshot.jpg"
        abs_path = Path(settings.MEDIA_ROOT) / rel_name
        cv2.imwrite(str(abs_path), frame)
        profile.face_image.name = rel_name
        saved_image_path = abs_path

    if saved_image_path and Path(saved_image_path).exists():
        engine = EmotionStressInferenceEngine.get_instance()
        emb = engine.extract_primary_face_embedding(str(saved_image_path))
        if emb:
            profile.face_embedding = json.dumps(emb)

    try:
        profile.save()
    except IntegrityError:
        return JsonResponse({"error": "Employee ID or Email conflict."}, status=400)

    if profile.face_image:
        EmployeeFaceSample.objects.get_or_create(
            person=profile,
            image=profile.face_image.name,
            defaults={"step_label": "Admin Enrolled Photo", "match_score": 1.0},
        )

    AdminActionLog.objects.create(
        action_type="ENROLL_PERSON",
        target_person=profile,
        recipient=profile.employee_id,
        subject=f"Admin Created/Updated {profile.full_name}",
        message_body=f"Department: {profile.department}, Email: {profile.email or 'N/A'}",
        delivery_status="Approved & Active",
        performed_by=request.session.get("admin_user", "admin"),
    )

    return JsonResponse(
        {
            "employee_id": profile.employee_id,
            "full_name": profile.full_name,
            "email": profile.email,
            "department": profile.department,
            "has_embedding": bool(profile.face_embedding),
            "image_url": profile.face_image.url if profile.face_image else "",
        },
        status=201,
    )


@admin_required
def approve_person_api(request):
    if request.method != "POST":
        return JsonResponse({"error": "POST required"}, status=405)

    emp_id = (request.POST.get("employee_id") or "").strip()
    decision = (request.POST.get("decision") or "approved").strip().lower()
    if decision not in {EmployeeProfile.STATUS_APPROVED, EmployeeProfile.STATUS_REJECTED}:
        return JsonResponse({"error": "Invalid decision."}, status=400)

    profile = EmployeeProfile.objects.filter(employee_id=emp_id).first()
    if profile is None:
        return JsonResponse({"error": "Employee not found."}, status=404)

    profile.approval_status = decision
    profile.is_enrolled = decision == EmployeeProfile.STATUS_APPROVED
    profile.save()

    AdminActionLog.objects.create(
        action_type="APPROVE_PERSON" if decision == "approved" else "REJECT_PERSON",
        target_person=profile,
        recipient=profile.employee_id,
        subject=f"Profile {decision.title()}: {profile.full_name}",
        message_body=f"Email: {profile.email}, Verification: {round(profile.verification_score * 100, 1)}%",
        delivery_status=decision.title(),
        performed_by=request.session.get("admin_user", "admin"),
    )
    return JsonResponse({"ok": True, "employee_id": emp_id, "approval_status": decision})


@admin_required
def update_person_api(request):
    if request.method != "POST":
        return JsonResponse({"error": "POST required"}, status=405)

    orig_emp_id = (request.POST.get("orig_employee_id") or "").strip()
    new_emp_id = (request.POST.get("employee_id") or "").strip()[:64]
    full_name = (request.POST.get("full_name") or "").strip()[:120]
    email = (request.POST.get("email") or "").strip().lower()
    phone = (request.POST.get("phone") or "").strip()[:32]
    department = (request.POST.get("department") or "").strip()[:100]
    designation = (request.POST.get("designation") or "").strip()[:100]
    approval_status = (request.POST.get("approval_status") or "").strip().lower()

    profile = EmployeeProfile.objects.filter(employee_id=orig_emp_id).first()
    if profile is None:
        return JsonResponse({"error": "Profile not found."}, status=404)

    if not new_emp_id or not full_name:
        return JsonResponse({"error": "Employee ID and Full Name are required."}, status=400)

    if new_emp_id != orig_emp_id and EmployeeProfile.objects.filter(employee_id=new_emp_id).exists():
        return JsonResponse({"error": f"Employee ID '{new_emp_id}' already exists."}, status=400)

    if email and EmployeeProfile.objects.filter(email__iexact=email).exclude(id=profile.id).exists():
        return JsonResponse({"error": f"Email '{email}' is already used by another profile."}, status=400)

    profile.employee_id = new_emp_id
    profile.full_name = full_name
    profile.email = email
    profile.phone = phone
    if department:
        profile.department = department
    if designation:
        profile.designation = designation
    if approval_status in {
        EmployeeProfile.STATUS_APPROVED,
        EmployeeProfile.STATUS_PENDING,
        EmployeeProfile.STATUS_REJECTED,
    }:
        profile.approval_status = approval_status
        profile.is_enrolled = approval_status == EmployeeProfile.STATUS_APPROVED

    if "face_image" in request.FILES:
        photo = request.FILES["face_image"]
        profile.face_image.save(f"{new_emp_id}_{photo.name}", photo, save=False)
        saved_path = Path(settings.MEDIA_ROOT) / profile.face_image.name
        if saved_path.exists():
            emb = EmotionStressInferenceEngine.get_instance().extract_primary_face_embedding(str(saved_path))
            if emb:
                profile.face_embedding = json.dumps(emb)

    try:
        profile.save()
    except IntegrityError:
        return JsonResponse({"error": "Duplicate Employee ID or Email."}, status=400)

    if new_emp_id != orig_emp_id:
        StressDetectionLog.objects.filter(employee_id=orig_emp_id).update(employee_id=new_emp_id)

    AdminActionLog.objects.create(
        action_type="UPDATE_PERSON",
        target_person=profile,
        recipient=profile.employee_id,
        subject=f"Updated Profile: {profile.full_name}",
        message_body=f"ID: {profile.employee_id}, Email: {profile.email}, Status: {profile.approval_status}",
        delivery_status="Updated",
        performed_by=request.session.get("admin_user", "admin"),
    )
    return JsonResponse({"ok": True, "employee_id": profile.employee_id, "full_name": profile.full_name})


@admin_required
def delete_person_api(request):
    if request.method != "POST":
        return JsonResponse({"error": "POST required"}, status=405)

    emp_id = (request.POST.get("employee_id") or "").strip()
    profile = EmployeeProfile.objects.filter(employee_id=emp_id).first()
    if profile is None:
        return JsonResponse({"error": "Employee not found."}, status=404)

    deleted_name = profile.full_name
    AdminActionLog.objects.create(
        action_type="DELETE_PERSON",
        target_person=None,
        recipient=emp_id,
        subject=f"Deleted Profile: {deleted_name} ({emp_id})",
        message_body=f"Removed profile, face samples, and detection logs for {deleted_name}",
        delivery_status="Deleted",
        performed_by=request.session.get("admin_user", "admin"),
    )
    StressDetectionLog.objects.filter(employee_id=emp_id).delete()
    UserImagePredictinModel.objects.filter(loginid=emp_id).delete()
    profile.delete()
    return JsonResponse({"ok": True, "deleted": emp_id})


@admin_required
def purge_guests_api(request):
    """Remove temporary auto-tracked PERSON-* profiles that were never formally enrolled."""
    if request.method != "POST":
        return JsonResponse({"error": "POST required"}, status=405)

    guests = EmployeeProfile.objects.filter(is_enrolled=False, registration_source="admin")
    guest_ids = list(guests.values_list("employee_id", flat=True))
    if guest_ids:
        StressDetectionLog.objects.filter(employee_id__in=guest_ids).delete()
        UserImagePredictinModel.objects.filter(loginid__in=guest_ids).delete()
        guests.delete()
    return JsonResponse({"ok": True, "purged_count": len(guest_ids)})


@admin_required
def dismiss_alerts_api(request):
    """Acknowledge/dismiss active sustained High Stress alerts for one person or all."""
    if request.method != "POST":
        return JsonResponse({"error": "POST required"}, status=405)

    emp_id = (request.POST.get("employee_id") or "").strip()
    qs = StressDetectionLog.objects.filter(is_alert_triggered=True, alert_acknowledged=False)
    if emp_id:
        qs = qs.filter(employee_id=emp_id)
    updated = qs.update(alert_acknowledged=True)
    return JsonResponse({"ok": True, "dismissed_count": updated})


@admin_required
def export_excel_report(request):
    """Download Daily + Monthly + Action Log workbook as .xlsx."""
    selected_date = _parse_date(request.GET.get("date", ""))
    year, month = _parse_month(request.GET.get("month", ""))
    xlsx_bytes = build_stress_excel_workbook(selected_date, year, month)

    AdminActionLog.objects.create(
        action_type="EXPORT_EXCEL",
        recipient=f"Daily {selected_date.isoformat()} / Monthly {year:04d}-{month:02d}",
        subject="Excel Stress Report Exported",
        message_body="Downloaded multi-sheet .xlsx workbook",
        delivery_status="Downloaded",
        performed_by=request.session.get("admin_user", "admin"),
    )

    filename = f"IT_Stress_Report_{selected_date.isoformat()}.xlsx"
    response = HttpResponse(
        xlsx_bytes,
        content_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    )
    response["Content-Disposition"] = f'attachment; filename="{filename}"'
    return response


@admin_required
def send_ceo_report_api(request):
    if request.method != "POST":
        return JsonResponse({"error": "POST required"}, status=405)

    env_cfg = load_email_env_config()
    ceo_email = (request.POST.get("ceo_email") or env_cfg["ceo_email"]).strip()
    selected_date = _parse_date(request.POST.get("date", ""))
    custom_note = (request.POST.get("custom_note") or "").strip()
    custom_subject = (request.POST.get("custom_subject") or "").strip()

    action = send_ceo_report(
        ceo_email=ceo_email,
        target_date=selected_date,
        custom_note=custom_note,
        custom_subject=custom_subject,
        performed_by=request.session.get("admin_user", "admin"),
    )
    return JsonResponse(
        {
            "id": action.id,
            "recipient": action.recipient,
            "subject": action.subject,
            "delivery_status": action.delivery_status,
            "timestamp": timezone.localtime(action.timestamp).strftime("%Y-%m-%d %H:%M:%S"),
        },
        status=201,
    )


@admin_required
def send_person_message_api(request):
    if request.method != "POST":
        return JsonResponse({"error": "POST required"}, status=405)

    emp_id = (request.POST.get("employee_id") or "").strip()
    message_text = (request.POST.get("message_text") or "").strip()
    action_label = (request.POST.get("action_label") or "Wellness Message Sent").strip()
    custom_subject = (request.POST.get("custom_subject") or "").strip()
    selected_date = _parse_date(request.POST.get("date", ""))

    if not emp_id or not message_text:
        return JsonResponse({"error": "Employee ID and message text are required."}, status=400)

    if not EmployeeProfile.objects.filter(employee_id=emp_id).exists():
        return JsonResponse({"error": f"Unknown person ID: {emp_id}"}, status=404)

    action = send_person_message(
        employee_id=emp_id,
        message_text=message_text,
        action_label=action_label,
        custom_subject=custom_subject,
        target_date=selected_date,
        performed_by=request.session.get("admin_user", "admin"),
    )
    return JsonResponse(
        {
            "id": action.id,
            "employee_id": emp_id,
            "recipient": action.recipient,
            "delivery_status": action.delivery_status,
            "timestamp": timezone.localtime(action.timestamp).strftime("%Y-%m-%d %H:%M:%S"),
        },
        status=201,
    )


@admin_required
def update_daily_action_api(request):
    if request.method != "POST":
        return JsonResponse({"error": "POST required"}, status=405)

    emp_id = (request.POST.get("employee_id") or "").strip()
    action_taken = (request.POST.get("action_taken") or "").strip()
    action_notes = (request.POST.get("action_notes") or "").strip()
    selected_date = _parse_date(request.POST.get("date", ""))

    summary = DailyPersonStressSummary.objects.filter(
        person__employee_id=emp_id, date=selected_date
    ).first()
    if summary is None:
        return JsonResponse({"error": "Daily summary not found for this person/date."}, status=404)

    if action_taken:
        summary.action_taken = action_taken[:160]
    if action_notes:
        summary.action_notes = action_notes
    summary.save()

    AdminActionLog.objects.create(
        action_type="UPDATE_ACTION",
        target_person=summary.person,
        recipient=summary.person.employee_id,
        subject=f"Action Updated: {summary.action_taken}",
        message_body=action_notes or summary.action_taken,
        delivery_status="Recorded",
        performed_by=request.session.get("admin_user", "admin"),
    )
    return JsonResponse({"ok": True, "action_taken": summary.action_taken})


@admin_required
def stress_logs_api(request):
    """JSON endpoint powering Executive Dashboard KPIs, charts, daily/monthly data, and logs."""
    selected_date = _parse_date(request.GET.get("date", ""))
    year, month = _parse_month(request.GET.get("month", ""))

    qs = StressDetectionLog.objects.all()
    stress_filter = (request.GET.get("stress_category") or "").strip()
    camera_filter = (request.GET.get("camera_id") or "").strip()
    alerts_only = request.GET.get("alerts_only") == "1"

    if stress_filter:
        qs = qs.filter(stress_category=stress_filter)
    if camera_filter:
        qs = qs.filter(camera_id__icontains=camera_filter)
    if alerts_only:
        qs = qs.filter(is_alert_triggered=True)

    total_logs = qs.count()
    stress_counts_raw = qs.values("stress_category").annotate(count=Count("id"))
    stress_map = {row["stress_category"]: row["count"] for row in stress_counts_raw}

    emotion_counts_raw = qs.values("dominant_emotion").annotate(count=Count("id"))
    emotion_raw_map = {row["dominant_emotion"]: row["count"] for row in emotion_counts_raw}
    emotion_counts = {emo: emotion_raw_map.get(emo, 0) for emo in EMOTION_LABELS}

    avg_conf = qs.aggregate(avg=Avg("confidence_score"))["avg"] or 0.0
    alerts_count = qs.filter(is_alert_triggered=True).count()

    existing_emp_ids = set(EmployeeProfile.objects.values_list("employee_id", flat=True))
    seen_alert_emps = set()
    recent_alerts = []
    for item in StressDetectionLog.objects.filter(
        is_alert_triggered=True,
        alert_acknowledged=False,
        employee_id__in=existing_emp_ids,
    ):
        if item.employee_id in seen_alert_emps:
            continue
        seen_alert_emps.add(item.employee_id)
        recent_alerts.append(
            {
                "id": item.id,
                "timestamp": timezone.localtime(item.timestamp).strftime("%Y-%m-%d %H:%M:%S"),
                "camera_id": item.camera_id,
                "employee_id": item.employee_id,
                "dominant_emotion": item.dominant_emotion,
                "confidence_score": round(item.confidence_score * 100, 1),
                "sustained_seconds": round(item.sustained_seconds, 1),
            }
        )
        if len(recent_alerts) >= 10:
            break

    recent_logs = [
        {
            "id": item.id,
            "timestamp": timezone.localtime(item.timestamp).strftime("%Y-%m-%d %H:%M:%S"),
            "camera_id": item.camera_id,
            "employee_id": item.employee_id,
            "source_type": item.source_type,
            "dominant_emotion": item.dominant_emotion,
            "stress_category": item.stress_category,
            "confidence_score": round(item.confidence_score * 100, 1),
            "is_alert_triggered": item.is_alert_triggered,
            "sustained_seconds": round(item.sustained_seconds, 1),
        }
        for item in qs[:50]
    ]

    daily = get_daily_report(selected_date)
    monthly = get_monthly_report(year, month)
    actions = [
        {
            "timestamp": timezone.localtime(a.timestamp).strftime("%Y-%m-%d %H:%M:%S"),
            "action_type": a.action_type,
            "target_person": a.target_person.full_name if a.target_person else "-",
            "recipient": a.recipient,
            "subject": a.subject,
            "delivery_status": a.delivery_status,
        }
        for a in AdminActionLog.objects.select_related("target_person").all()[:15]
    ]

    return JsonResponse(
        {
            "summary": {
                "total_logs": total_logs,
                "high_stress_count": stress_map.get(STRESS_HIGH, 0),
                "moderate_stress_count": stress_map.get(STRESS_MODERATE, 0),
                "low_stress_count": stress_map.get(STRESS_LOW, 0),
                "alerts_count": alerts_count,
                "avg_confidence": round(avg_conf * 100, 1),
            },
            "emotion_counts": emotion_counts,
            "recent_alerts": recent_alerts,
            "logs": recent_logs,
            "daily": daily,
            "monthly": monthly,
            "actions": actions,
        }
    )


@admin_required
def AdminKNNResults(request):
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
