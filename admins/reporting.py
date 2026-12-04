"""Daily/monthly stress aggregation, Excel export, CEO dispatch, and person messaging."""
from datetime import date, datetime, time as dt_time
from email.message import EmailMessage as PyEmailMessage
from io import BytesIO
import json
import os
from pathlib import Path
import smtplib
from typing import Any, Dict, List, Optional, Tuple

from django.conf import settings
from django.db import IntegrityError, close_old_connections, transaction
from django.db.models import Max, Sum
from django.utils import timezone
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill

from ml_engine.stress_mapping import (
    STRESS_HIGH,
    STRESS_LOW,
    STRESS_MODERATE,
)
from users.models import (
    AdminActionLog,
    DailyPersonStressSummary,
    EmployeeProfile,
    StressDetectionLog,
)


def _compute_dominant_stress(high: int, moderate: int, low: int) -> str:
    if high >= moderate and high >= low and high > 0:
        return STRESS_HIGH
    if moderate >= low and moderate > 0:
        return STRESS_MODERATE
    return STRESS_LOW


def record_person_detection(payload: Dict[str, Any]) -> None:
    """
    Atomically persist a person's detection without collisions or duplicate daily rows.
    Guarantees exactly one DailyPersonStressSummary per (person, date).
    """
    close_old_connections()
    try:
        emp_id = (payload.get("employee_id") or "PERSON-01").strip()[:64]
        full_name = (payload.get("full_name") or emp_id).strip()[:120]
        camera_id = (payload.get("camera_id") or "CAM-01").strip()[:64]
        source_type = (payload.get("source_type") or "webcam").strip()[:20]
        emotion = (payload.get("dominant_emotion") or "neutral").strip().lower()[:32]
        stress_cat = (payload.get("stress_category") or STRESS_LOW).strip()[:64]
        conf = float(payload.get("confidence_score") or 0.0)
        is_alert = bool(payload.get("is_alert_triggered", False))
        sustained = float(payload.get("sustained_seconds") or 0.0)

        today = timezone.localdate()
        now_dt = timezone.now()

        with transaction.atomic():
            person, created = EmployeeProfile.objects.get_or_create(
                employee_id=emp_id,
                defaults={
                    "full_name": full_name,
                    "is_enrolled": False,
                },
            )

            # Deduplication check: skip identical person log within 1.5s unless an alert fired
            last_log = (
                StressDetectionLog.objects.filter(employee_id=emp_id)
                .order_by("-timestamp")
                .first()
            )
            if (
                last_log is not None
                and not is_alert
                and (now_dt - last_log.timestamp).total_seconds() < 1.5
            ):
                return

            StressDetectionLog.objects.create(
                camera_id=camera_id,
                employee_id=emp_id,
                source_type=source_type,
                dominant_emotion=emotion,
                stress_category=stress_cat,
                confidence_score=conf,
                is_alert_triggered=is_alert,
                sustained_seconds=sustained,
            )

            try:
                summary, _ = DailyPersonStressSummary.objects.get_or_create(
                    person=person,
                    date=today,
                    defaults={
                        "last_camera_id": camera_id,
                    },
                )
            except IntegrityError:
                summary = DailyPersonStressSummary.objects.get(person=person, date=today)

            prev_total = summary.total_detections
            new_total = prev_total + 1
            summary.total_detections = new_total
            summary.avg_confidence = round(
                ((summary.avg_confidence * prev_total) + conf) / new_total, 4
            )

            if stress_cat == STRESS_HIGH:
                summary.high_stress_count += 1
            elif stress_cat == STRESS_MODERATE:
                summary.moderate_stress_count += 1
            else:
                summary.low_stress_count += 1

            try:
                breakdown = json.loads(summary.emotion_breakdown or "{}")
                if not isinstance(breakdown, dict):
                    breakdown = {}
            except Exception:
                breakdown = {}
            breakdown[emotion] = int(breakdown.get(emotion, 0)) + 1
            summary.emotion_breakdown = json.dumps(breakdown)

            if breakdown:
                summary.dominant_emotion = max(breakdown.items(), key=lambda kv: kv[1])[0]
            summary.dominant_stress_category = _compute_dominant_stress(
                summary.high_stress_count,
                summary.moderate_stress_count,
                summary.low_stress_count,
            )
            summary.peak_sustained_seconds = max(
                float(summary.peak_sustained_seconds or 0.0), sustained
            )
            if is_alert:
                summary.alert_count += 1
                if summary.action_taken == "Monitoring":
                    summary.action_taken = "High Stress Flagged - Action Pending"
            summary.last_camera_id = camera_id
            summary.save()
    finally:
        close_old_connections()


def get_daily_report(target_date: Optional[date] = None) -> Dict[str, Any]:
    """Return all per-person daily summaries and totals for `target_date`."""
    day = target_date or timezone.localdate()
    summaries = (
        DailyPersonStressSummary.objects.select_related("person")
        .filter(date=day)
        .order_by("-high_stress_count", "person__employee_id")
    )

    rows: List[Dict[str, Any]] = []
    tot_high = tot_mod = tot_low = tot_alerts = tot_det = 0
    for s in summaries:
        tot_det += s.total_detections
        tot_high += s.high_stress_count
        tot_mod += s.moderate_stress_count
        tot_low += s.low_stress_count
        tot_alerts += s.alert_count
        rows.append(
            {
                "summary_id": s.id,
                "employee_id": s.person.employee_id,
                "full_name": s.person.full_name,
                "department": s.person.department,
                "email": s.person.email,
                "date": s.date.isoformat(),
                "total_detections": s.total_detections,
                "high_stress_count": s.high_stress_count,
                "moderate_stress_count": s.moderate_stress_count,
                "low_stress_count": s.low_stress_count,
                "dominant_emotion": s.dominant_emotion,
                "dominant_stress_category": s.dominant_stress_category,
                "avg_confidence_pct": round(s.avg_confidence * 100.0, 1),
                "peak_sustained_seconds": round(s.peak_sustained_seconds, 1),
                "alert_count": s.alert_count,
                "action_taken": s.action_taken,
                "action_notes": s.action_notes,
                "last_camera_id": s.last_camera_id,
                "last_updated": timezone.localtime(s.last_updated).strftime("%H:%M:%S"),
            }
        )

    return {
        "date": day.isoformat(),
        "persons": rows,
        "totals": {
            "people_count": len(rows),
            "total_detections": tot_det,
            "high_stress_count": tot_high,
            "moderate_stress_count": tot_mod,
            "low_stress_count": tot_low,
            "alert_count": tot_alerts,
        },
    }


def get_time_window_logs(
    target_date: Optional[date] = None,
    start_time: Optional[dt_time] = None,
    end_time: Optional[dt_time] = None,
) -> Dict[str, Any]:
    """
    Aggregate per-person detections for a specific date and time-of-day window
    (e.g., End-of-Day 17:30 - 18:30).
    """
    day = target_date or timezone.localdate()
    start_t = start_time or dt_time(0, 0)
    end_t = end_time or dt_time(23, 59, 59)

    tz = timezone.get_current_timezone()
    start_dt = timezone.make_aware(datetime.combine(day, start_t), tz)
    end_dt = timezone.make_aware(datetime.combine(day, end_t), tz)

    logs = StressDetectionLog.objects.filter(timestamp__range=(start_dt, end_dt)).order_by("timestamp")
    names_map = {
        p.employee_id: p.full_name
        for p in EmployeeProfile.objects.all()
    }

    per_person: Dict[str, Dict[str, Any]] = {}
    for item in logs:
        eid = item.employee_id
        bucket = per_person.setdefault(
            eid,
            {
                "employee_id": eid,
                "full_name": names_map.get(eid, eid),
                "total_detections": 0,
                "high_stress_count": 0,
                "moderate_stress_count": 0,
                "low_stress_count": 0,
                "alert_count": 0,
                "peak_sustained_seconds": 0.0,
                "emotions": {},
                "last_seen": "",
            },
        )
        bucket["total_detections"] += 1
        if item.stress_category == STRESS_HIGH:
            bucket["high_stress_count"] += 1
        elif item.stress_category == STRESS_MODERATE:
            bucket["moderate_stress_count"] += 1
        else:
            bucket["low_stress_count"] += 1
        if item.is_alert_triggered:
            bucket["alert_count"] += 1
        bucket["peak_sustained_seconds"] = max(
            bucket["peak_sustained_seconds"], round(float(item.sustained_seconds or 0.0), 1)
        )
        bucket["emotions"][item.dominant_emotion] = bucket["emotions"].get(item.dominant_emotion, 0) + 1
        bucket["last_seen"] = timezone.localtime(item.timestamp).strftime("%H:%M:%S")

    rows: List[Dict[str, Any]] = []
    for b in per_person.values():
        dom_emo = max(b["emotions"].items(), key=lambda kv: kv[1])[0] if b["emotions"] else "neutral"
        dom_stress = _compute_dominant_stress(
            b["high_stress_count"], b["moderate_stress_count"], b["low_stress_count"]
        )
        rows.append(
            {
                **b,
                "dominant_emotion": dom_emo,
                "dominant_stress_category": dom_stress,
            }
        )
    rows.sort(key=lambda r: (-r["high_stress_count"], r["employee_id"]))

    return {
        "date": day.isoformat(),
        "start_time": start_t.strftime("%H:%M"),
        "end_time": end_t.strftime("%H:%M"),
        "persons": rows,
        "total_events": logs.count(),
    }


def get_monthly_report(year: int, month: int) -> Dict[str, Any]:
    """Return monthly per-person aggregation and day-by-day trend for (year, month)."""
    qs = DailyPersonStressSummary.objects.select_related("person").filter(
        date__year=year, date__month=month
    )

    per_person_raw = (
        qs.values(
            "person__employee_id",
            "person__full_name",
            "person__department",
            "person__email",
        )
        .annotate(
            total_detections=Sum("total_detections"),
            high_stress_count=Sum("high_stress_count"),
            moderate_stress_count=Sum("moderate_stress_count"),
            low_stress_count=Sum("low_stress_count"),
            alert_count=Sum("alert_count"),
            peak_sustained_seconds=Max("peak_sustained_seconds"),
        )
        .order_by("-high_stress_count", "person__employee_id")
    )

    person_days: Dict[str, int] = {}
    person_actions: Dict[str, List[str]] = {}
    for row in qs:
        eid = row.person.employee_id
        person_days[eid] = person_days.get(eid, 0) + 1
        if row.action_taken and row.action_taken != "Monitoring":
            person_actions.setdefault(eid, [])
            if row.action_taken not in person_actions[eid]:
                person_actions[eid].append(row.action_taken)

    persons: List[Dict[str, Any]] = []
    for p in per_person_raw:
        eid = p["person__employee_id"]
        high = p["high_stress_count"] or 0
        mod = p["moderate_stress_count"] or 0
        low = p["low_stress_count"] or 0
        persons.append(
            {
                "employee_id": eid,
                "full_name": p["person__full_name"],
                "department": p["person__department"],
                "email": p["person__email"],
                "days_monitored": person_days.get(eid, 0),
                "total_detections": p["total_detections"] or 0,
                "high_stress_count": high,
                "moderate_stress_count": mod,
                "low_stress_count": low,
                "alert_count": p["alert_count"] or 0,
                "peak_sustained_seconds": round(float(p["peak_sustained_seconds"] or 0.0), 1),
                "monthly_stress_level": _compute_dominant_stress(high, mod, low),
                "actions_taken": ", ".join(person_actions.get(eid, [])) or "Monitoring",
            }
        )

    daily_trend_raw = (
        qs.values("date")
        .annotate(
            high=Sum("high_stress_count"),
            moderate=Sum("moderate_stress_count"),
            low=Sum("low_stress_count"),
            alerts=Sum("alert_count"),
            total=Sum("total_detections"),
        )
        .order_by("date")
    )
    daily_trend = [
        {
            "date": d["date"].isoformat(),
            "high": d["high"] or 0,
            "moderate": d["moderate"] or 0,
            "low": d["low"] or 0,
            "alerts": d["alerts"] or 0,
            "total": d["total"] or 0,
        }
        for d in daily_trend_raw
    ]

    return {
        "month": f"{year:04d}-{month:02d}",
        "persons": persons,
        "daily_trend": daily_trend,
    }


def build_stress_excel_workbook(
    target_date: Optional[date] = None,
    year: Optional[int] = None,
    month: Optional[int] = None,
) -> bytes:
    """Create a multi-sheet styled Excel (.xlsx) workbook with Daily, Monthly, and Action logs."""
    day = target_date or timezone.localdate()
    yr = year or day.year
    mo = month or day.month

    daily = get_daily_report(day)
    monthly = get_monthly_report(yr, mo)
    actions = AdminActionLog.objects.select_related("target_person").all()[:200]

    wb = Workbook()

    header_fill = PatternFill(start_color="0F172A", end_color="0F172A", fill_type="solid")
    header_font = Font(color="FFFFFF", bold=True)
    high_fill = PatternFill(start_color="FEE2E2", end_color="FEE2E2", fill_type="solid")
    mod_fill = PatternFill(start_color="FEF3C7", end_color="FEF3C7", fill_type="solid")
    low_fill = PatternFill(start_color="D1FAE5", end_color="D1FAE5", fill_type="solid")

    def style_header(ws, headers):
        ws.append(headers)
        for col_idx in range(1, len(headers) + 1):
            cell = ws.cell(row=1, column=col_idx)
            cell.fill = header_fill
            cell.font = header_font
            cell.alignment = Alignment(horizontal="center", vertical="center")

    def stress_fill(val: str):
        if val == STRESS_HIGH:
            return high_fill
        if val == STRESS_MODERATE:
            return mod_fill
        return low_fill

    def autofit(ws):
        for col in ws.columns:
            max_len = 12
            col_letter = col[0].column_letter
            for cell in col:
                max_len = max(max_len, len(str(cell.value or "")) + 3)
            ws.column_dimensions[col_letter].width = min(42, max_len)

    # Sheet 1: Daily Report
    ws_daily = wb.active
    ws_daily.title = f"Daily {day.isoformat()}"
    style_header(
        ws_daily,
        [
            "Employee ID",
            "Full Name",
            "Department",
            "Date",
            "Camera ID",
            "Total Detections",
            "High Stress",
            "Moderate Stress",
            "Low/Normal",
            "Dominant Emotion",
            "Stress Level",
            "Avg Confidence (%)",
            "Peak Sustained (s)",
            "Alerts",
            "Action Taken",
            "Action Notes",
        ],
    )
    for r in daily["persons"]:
        ws_daily.append(
            [
                r["employee_id"],
                r["full_name"],
                r["department"],
                r["date"],
                r["last_camera_id"],
                r["total_detections"],
                r["high_stress_count"],
                r["moderate_stress_count"],
                r["low_stress_count"],
                r["dominant_emotion"],
                r["dominant_stress_category"],
                r["avg_confidence_pct"],
                r["peak_sustained_seconds"],
                r["alert_count"],
                r["action_taken"],
                r["action_notes"],
            ]
        )
        ws_daily.cell(row=ws_daily.max_row, column=11).fill = stress_fill(
            r["dominant_stress_category"]
        )
    autofit(ws_daily)

    # Sheet 2: Monthly Report
    ws_monthly = wb.create_sheet(title=f"Monthly {yr:04d}-{mo:02d}")
    style_header(
        ws_monthly,
        [
            "Employee ID",
            "Full Name",
            "Department",
            "Days Monitored",
            "Total Detections",
            "High Stress",
            "Moderate Stress",
            "Low/Normal",
            "Total Alerts",
            "Peak Sustained (s)",
            "Monthly Stress Level",
            "Actions Taken",
        ],
    )
    for r in monthly["persons"]:
        ws_monthly.append(
            [
                r["employee_id"],
                r["full_name"],
                r["department"],
                r["days_monitored"],
                r["total_detections"],
                r["high_stress_count"],
                r["moderate_stress_count"],
                r["low_stress_count"],
                r["alert_count"],
                r["peak_sustained_seconds"],
                r["monthly_stress_level"],
                r["actions_taken"],
            ]
        )
        ws_monthly.cell(row=ws_monthly.max_row, column=11).fill = stress_fill(
            r["monthly_stress_level"]
        )
    autofit(ws_monthly)

    # Sheet 3: Admin Actions Log
    ws_actions = wb.create_sheet(title="Admin Actions")
    style_header(
        ws_actions,
        [
            "Timestamp",
            "Action Type",
            "Target Person",
            "Recipient",
            "Subject",
            "Message / Summary",
            "Delivery Status",
            "Performed By",
        ],
    )
    for act in actions:
        ws_actions.append(
            [
                timezone.localtime(act.timestamp).strftime("%Y-%m-%d %H:%M:%S"),
                act.action_type,
                act.target_person.full_name if act.target_person else "-",
                act.recipient,
                act.subject,
                act.message_body,
                act.delivery_status,
                act.performed_by,
            ]
        )
    autofit(ws_actions)

    buf = BytesIO()
    wb.save(buf)
    return buf.getvalue()


def load_email_env_config() -> Dict[str, Any]:
    """Read live SMTP & signature settings from Code/StressDetection/.env (with os.environ fallback)."""
    env_file = Path(settings.BASE_DIR) / ".env"
    file_vals: Dict[str, str] = {}
    if env_file.exists():
        for raw_line in env_file.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            k = k.strip()
            v = v.strip()
            if len(v) >= 2 and ((v[0] == '"' and v[-1] == '"') or (v[0] == "'" and v[-1] == "'")):
                v = v[1:-1]
            file_vals[k] = v.replace("\\n", "\n")

    def _get(key: str, default: str = "") -> str:
        return file_vals.get(key) if key in file_vals else os.environ.get(key, default)

    admin_email = _get("ADMIN_EMAIL", getattr(settings, "EMAIL_HOST_USER", "")).strip()
    admin_app_pw = _get("ADMIN_APP_PASSWORD", getattr(settings, "EMAIL_HOST_PASSWORD", "")).strip()
    ceo_email = _get("CEO_EMAIL", getattr(settings, "CEO_EMAIL", "ceo@company.com")).strip()
    smtp_host = _get("EMAIL_HOST", getattr(settings, "EMAIL_HOST", "smtp.gmail.com")).strip()
    smtp_port = int(_get("EMAIL_PORT", str(getattr(settings, "EMAIL_PORT", 587))) or 587)
    use_tls = _get("EMAIL_USE_TLS", "True").strip().lower() in ("true", "1", "yes")
    signature = _get(
        "EMAIL_SIGNATURE",
        getattr(
            settings,
            "EMAIL_SIGNATURE",
            "Best Regards,\nHR & IT Stress Monitoring Admin\nStress Detection in IT Professionals",
        ),
    ).strip()

    is_placeholder = (
        not admin_email
        or not admin_app_pw
        or admin_email.startswith("your-")
        or admin_app_pw.startswith("your-")
    )

    return {
        "admin_email": admin_email,
        "admin_app_password": admin_app_pw,
        "ceo_email": ceo_email,
        "email_host": smtp_host,
        "email_port": smtp_port,
        "email_use_tls": use_tls,
        "signature": signature,
        "configured": not is_placeholder,
    }


def _append_signature(description: str, signature: str) -> str:
    body = (description or "").rstrip()
    sig = (signature or "").strip()
    if not sig:
        return body
    return f"{body}\n\n--\n{sig}"


def _try_send_email(
    to_email: str,
    subject: str,
    body: str,
    attachment_name: Optional[str] = None,
    attachment_bytes: Optional[bytes] = None,
) -> Tuple[bool, str]:
    """Send email directly over SMTP protocol using ADMIN_EMAIL, ADMIN_APP_PASSWORD & EMAIL_SIGNATURE from .env."""
    cfg = load_email_env_config()
    recipient = (to_email or "").strip()
    if not recipient:
        return False, "No recipient email address provided."

    full_body = _append_signature(body, cfg["signature"])

    if not cfg["configured"]:
        return (
            False,
            f"Saved locally (update ADMIN_EMAIL & ADMIN_APP_PASSWORD in .env to send via {cfg['email_host']})",
        )

    msg = PyEmailMessage()
    msg["Subject"] = subject
    msg["From"] = cfg["admin_email"]
    msg["To"] = recipient
    msg.set_content(full_body)

    if attachment_name and attachment_bytes:
        msg.add_attachment(
            attachment_bytes,
            maintype="application",
            subtype="vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            filename=attachment_name,
        )

    try:
        if cfg["email_port"] == 465 and not cfg["email_use_tls"]:
            with smtplib.SMTP_SSL(cfg["email_host"], cfg["email_port"], timeout=20) as server:
                server.login(cfg["admin_email"], cfg["admin_app_password"])
                server.send_message(msg)
        else:
            with smtplib.SMTP(cfg["email_host"], cfg["email_port"], timeout=20) as server:
                server.ehlo()
                if cfg["email_use_tls"]:
                    server.starttls()
                    server.ehlo()
                server.login(cfg["admin_email"], cfg["admin_app_password"])
                server.send_message(msg)
        return True, f"Sent directly via SMTP ({cfg['email_host']}) from {cfg['admin_email']} to {recipient}"
    except Exception as exc:
        return False, f"SMTP Error ({cfg['email_host']}): {exc}"


def send_ceo_report(
    ceo_email: str = "",
    target_date: Optional[date] = None,
    custom_note: str = "",
    custom_subject: str = "",
    performed_by: str = "admin",
) -> AdminActionLog:
    """Generate daily/monthly Excel report, archive to media/reports/, send via SMTP to CEO with .env signature."""
    cfg = load_email_env_config()
    target_ceo = (ceo_email or cfg["ceo_email"] or "ceo@company.com").strip()

    day = target_date or timezone.localdate()
    daily = get_daily_report(day)
    xlsx_bytes = build_stress_excel_workbook(day, day.year, day.month)

    reports_dir = Path(settings.MEDIA_ROOT) / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    filename = f"CEO_Stress_Report_{day.isoformat()}.xlsx"
    (reports_dir / filename).write_bytes(xlsx_bytes)

    totals = daily["totals"]
    subject = (custom_subject or f"IT Workplace Stress Executive Report - {day.isoformat()}").strip()
    body = (
        f"Dear CEO,\n\n"
        f"Please find below the Stress Detection Summary for {day.isoformat()} "
        f"(full Excel report attached: {filename}):\n\n"
        f"- People Monitored: {totals['people_count']}\n"
        f"- Total Detections: {totals['total_detections']}\n"
        f"- High Stress Events: {totals['high_stress_count']}\n"
        f"- Moderate Stress Events: {totals['moderate_stress_count']}\n"
        f"- Normal / Low Stress Events: {totals['low_stress_count']}\n"
        f"- Sustained Alerts Triggered: {totals['alert_count']}\n"
    )
    if custom_note:
        body += f"\nExecutive Description / Notes:\n{custom_note.strip()}\n"

    sent_ok, status = _try_send_email(
        to_email=target_ceo,
        subject=subject,
        body=body,
        attachment_name=filename,
        attachment_bytes=xlsx_bytes,
    )

    return AdminActionLog.objects.create(
        action_type="EMAIL_CEO",
        recipient=target_ceo,
        subject=subject,
        message_body=_append_signature(body, cfg["signature"]),
        delivery_status=f"{status} | File: /media/reports/{filename}",
        performed_by=performed_by,
    )


def send_person_message(
    employee_id: str,
    message_text: str,
    action_label: str = "Wellness Message Sent",
    custom_subject: str = "",
    target_date: Optional[date] = None,
    performed_by: str = "admin",
) -> AdminActionLog:
    """Send a wellness check-in email directly via SMTP with .env signature and record action taken."""
    cfg = load_email_env_config()
    day = target_date or timezone.localdate()
    person = EmployeeProfile.objects.get(employee_id=employee_id)

    subject = (custom_subject or f"Workplace Wellness Check-In ({person.full_name})").strip()
    recipient = person.email or f"{person.employee_id} (No Email)"
    _, status = _try_send_email(
        to_email=person.email,
        subject=subject,
        body=message_text,
    )

    summary = DailyPersonStressSummary.objects.filter(person=person, date=day).first()
    if summary is not None:
        summary.action_taken = action_label[:160]
        existing_notes = (summary.action_notes or "").strip()
        note_line = f"[{timezone.localtime().strftime('%H:%M')}] {action_label}: {message_text}"
        summary.action_notes = f"{existing_notes}\n{note_line}".strip()
        summary.save()

    StressDetectionLog.objects.filter(
        employee_id=employee_id, is_alert_triggered=True, alert_acknowledged=False
    ).update(alert_acknowledged=True)

    return AdminActionLog.objects.create(
        action_type="SEND_MESSAGE",
        target_person=person,
        recipient=recipient,
        subject=subject,
        message_body=_append_signature(message_text, cfg["signature"]),
        delivery_status=status,
        performed_by=performed_by,
    )
