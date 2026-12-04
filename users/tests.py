from datetime import time as dt_time
from io import BytesIO
from pathlib import Path
from unittest.mock import MagicMock, patch

from django.test import Client, TestCase
from django.utils import timezone
import numpy as np
from openpyxl import load_workbook

from admins.reporting import (
    get_daily_report,
    get_monthly_report,
    get_time_window_logs,
    load_email_env_config,
    record_person_detection,
    send_ceo_report,
)
from streaming.eod_scheduler import is_within_time_window
from ml_engine.face_identity import FaceIdentityMatcher, compute_face_embedding
from ml_engine.model_pipeline import DEFAULT_TEST_DIR, EmotionStressInferenceEngine
from ml_engine.stress_mapping import (
    STRESS_HIGH,
    STRESS_LOW,
    STRESS_MODERATE,
    TemporalStressSmoother,
    map_emotion_to_stress,
)
from streaming.camera_stream import parse_camera_source
from users.models import (
    AdminActionLog,
    CameraSourceConfig,
    DailyPersonStressSummary,
    EmployeeFaceSample,
    EmployeeProfile,
    StressDetectionLog,
)


class StressMappingAndIdentityTests(TestCase):
    def test_emotion_to_stress_mapping(self):
        self.assertEqual(map_emotion_to_stress("angry"), STRESS_HIGH)
        self.assertEqual(map_emotion_to_stress("fearful"), STRESS_HIGH)
        self.assertEqual(map_emotion_to_stress("disgusted"), STRESS_HIGH)
        self.assertEqual(map_emotion_to_stress("sad"), STRESS_MODERATE)
        self.assertEqual(map_emotion_to_stress("surprised"), STRESS_MODERATE)
        self.assertEqual(map_emotion_to_stress("happy"), STRESS_LOW)
        self.assertEqual(map_emotion_to_stress("neutral"), STRESS_LOW)

    def test_temporal_smoothing_and_sustained_alert(self):
        smoother = TemporalStressSmoother(
            window_size=6,
            confidence_threshold=0.5,
            alert_duration_seconds=5.0,
        )
        for i in range(4):
            state = smoother.update("happy", 0.85, now=float(i))
            self.assertEqual(state.stress_level, STRESS_LOW)
        spike = smoother.update("surprised", 0.70, now=5.0)
        self.assertEqual(spike.stress_level, STRESS_LOW)
        self.assertFalse(spike.alert_triggered)

        high_smoother = TemporalStressSmoother(window_size=5, confidence_threshold=0.45, alert_duration_seconds=5.0)
        high_smoother.update("angry", 0.90, now=10.0)
        high_state = high_smoother.update("fearful", 0.88, now=16.0)
        self.assertTrue(high_state.alert_triggered)

    def test_multi_face_identity_matching_has_no_collisions(self):
        gray = np.zeros((200, 300), dtype=np.uint8)
        gray[20:100, 20:100] = 90
        gray[20:100, 160:240] = 200
        emb1 = compute_face_embedding(gray[20:100, 20:100])
        matcher = FaceIdentityMatcher(similarity_threshold=0.55)
        matcher.load_profiles([{"employee_id": "EMP-1", "full_name": "Person One", "email": "p1@co.com", "embedding": emb1}])

        boxes = [(20, 20, 80, 80), (160, 20, 80, 80)]
        assigned = matcher.match_faces_in_frame(gray, boxes)
        self.assertEqual(len(assigned), 2)
        self.assertNotEqual(assigned[0]["employee_id"], assigned[1]["employee_id"])


class CameraSourceParsingTests(TestCase):
    def test_parse_webcam_and_cctv_sources(self):
        self.assertEqual(parse_camera_source("0", "webcam"), (0, "webcam"))
        self.assertEqual(
            parse_camera_source("rtsp://192.168.1.20:554/stream1", "cctv"),
            ("rtsp://192.168.1.20:554/stream1", "cctv"),
        )
        with self.assertRaises(ValueError):
            parse_camera_source("ftp://invalid-host/stream", "cctv")


class DailyMonthlyCollisionFreeAndAdminWorkflowTests(TestCase):
    def setUp(self):
        self.client = Client()

    def test_admin_only_authentication_required(self):
        # Unauthenticated redirects to AdminLogin; API returns 401
        self.assertEqual(self.client.get("/AdminDashboard/").status_code, 302)
        self.assertEqual(self.client.get("/api/stress-logs/").status_code, 401)
        self.assertEqual(self.client.get("/UserLogin/").status_code, 302)

        resp = self.client.post("/AdminLoginCheck/", {"loginid": "admin", "pswd": "admin"})
        self.assertEqual(resp.status_code, 302)
        self.assertEqual(self.client.get("/AdminDashboard/").status_code, 200)

    def test_zero_collision_and_zero_duplicate_daily_person_summaries(self):
        for _ in range(3):
            record_person_detection(
                {
                    "camera_id": "CAM-01",
                    "employee_id": "EMP-01",
                    "full_name": "Person One",
                    "source_type": "webcam",
                    "dominant_emotion": "angry",
                    "stress_category": STRESS_HIGH,
                    "confidence_score": 0.85,
                    "is_alert_triggered": True,
                    "sustained_seconds": 9.5,
                }
            )
            record_person_detection(
                {
                    "camera_id": "CAM-01",
                    "employee_id": "EMP-02",
                    "full_name": "Person Two",
                    "source_type": "webcam",
                    "dominant_emotion": "happy",
                    "stress_category": STRESS_LOW,
                    "confidence_score": 0.90,
                    "is_alert_triggered": False,
                    "sustained_seconds": 0.0,
                }
            )

        today = timezone.localdate()
        self.assertEqual(DailyPersonStressSummary.objects.filter(date=today).count(), 2)
        p1 = DailyPersonStressSummary.objects.get(person__employee_id="EMP-01", date=today)
        p2 = DailyPersonStressSummary.objects.get(person__employee_id="EMP-02", date=today)
        self.assertEqual(p1.dominant_stress_category, STRESS_HIGH)
        self.assertEqual(p2.dominant_stress_category, STRESS_LOW)

        daily = get_daily_report(today)
        self.assertEqual(daily["totals"]["people_count"], 2)
        monthly = get_monthly_report(today.year, today.month)
        self.assertEqual(len(monthly["persons"]), 2)

    def test_excel_export_ceo_report_and_person_message_actions(self):
        self.client.post("/AdminLoginCheck/", {"loginid": "admin", "pswd": "admin"})
        record_person_detection(
            {
                "camera_id": "CAM-01",
                "employee_id": "EMP-01",
                "full_name": "Person One",
                "source_type": "webcam",
                "dominant_emotion": "angry",
                "stress_category": STRESS_HIGH,
                "confidence_score": 0.91,
                "is_alert_triggered": True,
                "sustained_seconds": 12.0,
            }
        )
        EmployeeProfile.objects.filter(employee_id="EMP-01").update(email="person1@company.com")

        # 1. Message person who is flagged/monitored
        msg_resp = self.client.post(
            "/api/send-person-message/",
            {
                "employee_id": "EMP-01",
                "action_label": "Wellness Break Message Sent",
                "message_text": "Please take a short wellness break.",
            },
        )
        self.assertEqual(msg_resp.status_code, 201)
        summary = DailyPersonStressSummary.objects.get(person__employee_id="EMP-01")
        self.assertEqual(summary.action_taken, "Wellness Break Message Sent")

        # 2. Send report to CEO
        ceo_resp = self.client.post(
            "/api/send-ceo-report/",
            {"ceo_email": "ceo@company.com", "custom_note": "Daily executive briefing"},
        )
        self.assertEqual(ceo_resp.status_code, 201)

        # 3. Extract Excel (.xlsx)
        xls_resp = self.client.get("/api/export-excel/")
        self.assertEqual(xls_resp.status_code, 200)
        wb = load_workbook(BytesIO(xls_resp.content))
        self.assertGreaterEqual(len(wb.sheetnames), 3)

        # 4. Actions logged + Reports & Persons pages render
        self.assertGreaterEqual(AdminActionLog.objects.count(), 3)
        self.assertEqual(self.client.get("/AdminReports/").status_code, 200)
        self.assertEqual(self.client.get("/AdminPersons/").status_code, 200)
        self.assertEqual(self.client.get("/LiveMonitoring/").status_code, 200)

        # 5. Save camera preset
        cam_resp = self.client.post(
            "/api/camera-sources/save/",
            {
                "name": "Floor 2 CCTV",
                "source_type": "cctv",
                "stream_url": "rtsp://192.168.1.50:554/stream1",
                "camera_id": "CCTV-02",
            },
        )
        self.assertEqual(cam_resp.status_code, 201)
        self.assertEqual(CameraSourceConfig.objects.count(), 1)

    def test_enroll_person_and_auto_identify_on_image_upload(self):
        self.client.post("/AdminLoginCheck/", {"loginid": "admin", "pswd": "admin"})
        media_dir = Path(DEFAULT_TEST_DIR).parent.parent / "media"
        aman_photo = media_dir / "aman.jpeg"
        other_photo = media_dir / "test2.jpg"
        if not (aman_photo.exists() and other_photo.exists()):
            self.skipTest("Sample media photos not present")

        with open(aman_photo, "rb") as fp:
            enroll_resp = self.client.post(
                "/api/persons/enroll/",
                {
                    "employee_id": "EMP-AMAN",
                    "full_name": "Aman Kumar",
                    "email": "aman@company.com",
                    "department": "IT Ops",
                    "face_image": fp,
                },
            )
        self.assertEqual(enroll_resp.status_code, 201)
        self.assertTrue(enroll_resp.json()["has_embedding"])

        # Upload another copy/photo of Aman with AUTO identification
        with open(media_dir / "aman_ePVkPeR.jpeg", "rb") as fp:
            upload_resp = self.client.post(
                "/UploadImageAction/",
                {"employee_id": "AUTO", "file": fp},
            )
        self.assertEqual(upload_resp.status_code, 200)
        latest = upload_resp.context["latest_result"]
        self.assertEqual(latest["employee_id"], "EMP-AMAN")
        self.assertEqual(latest["full_name"], "Aman Kumar")
        self.assertTrue(latest["is_enrolled"])
        self.assertGreaterEqual(latest["match_score"], 0.90)

        # Upload a different person's photo -> must NOT falsely identify as Aman
        with open(other_photo, "rb") as fp:
            other_resp = self.client.post(
                "/UploadImageAction/",
                {"employee_id": "AUTO", "file": fp},
            )
        self.assertEqual(other_resp.status_code, 200)
        other_latest = other_resp.context["latest_result"]
        self.assertNotEqual(other_latest["employee_id"], "EMP-AMAN")
        self.assertFalse(other_latest["is_enrolled"])

    def test_employee_self_register_100pct_approval_update_and_delete(self):
        media_dir = Path(DEFAULT_TEST_DIR).parent.parent / "media"
        aman_photo = media_dir / "aman.jpeg"
        other_photo = media_dir / "test2.jpg"
        if not (aman_photo.exists() and other_photo.exists()):
            self.skipTest("Sample media photos not present")

        reg_page = self.client.get("/EmployeeRegister/")
        self.assertEqual(reg_page.status_code, 200)
        scan_token = reg_page.context["scan_token"]

        # Submitting before 100% verification must fail
        early_submit = self.client.post(
            "/EmployeeRegisterSubmit/",
            {
                "employee_id": "EMP-SELF-1",
                "full_name": "Aman Self",
                "email": "aman.self@company.com",
                "scan_token": scan_token,
            },
        )
        self.assertEqual(EmployeeProfile.objects.filter(employee_id="EMP-SELF-1").count(), 0)
        self.assertContains(early_submit, "100% live face verification")

        # Capture 5 verified steps (20% -> 100%) + confirm face swap mid-scan is rejected
        for step_idx in range(1, 6):
            if step_idx == 3:
                with open(other_photo, "rb") as bad_fp:
                    bad_resp = self.client.post(
                        "/api/employee/verify-face-step/",
                        {"scan_token": scan_token, "step_label": "Mismatch check", "frame": bad_fp},
                    )
                    self.assertEqual(bad_resp.status_code, 400)
            with open(aman_photo, "rb") as fp:
                step_resp = self.client.post(
                    "/api/employee/verify-face-step/",
                    {"scan_token": scan_token, "step_label": f"Step {step_idx}", "frame": fp},
                )
                self.assertEqual(step_resp.status_code, 200)
                payload = step_resp.json()
                self.assertEqual(payload["progress"], step_idx * 20)

        # Submit after 100% -> Welcome Aboard only, pending admin approval
        final_resp = self.client.post(
            "/EmployeeRegisterSubmit/",
            {
                "employee_id": "EMP-SELF-1",
                "full_name": "Aman Self",
                "email": "aman.self@company.com",
                "phone": "9998887776",
                "department": "Cloud Ops",
                "scan_token": scan_token,
            },
        )
        self.assertEqual(final_resp.status_code, 200)
        self.assertContains(final_resp, "Welcome Aboard")
        self.assertContains(final_resp, "Pending Admin Approval")

        prof = EmployeeProfile.objects.get(employee_id="EMP-SELF-1")
        self.assertEqual(prof.approval_status, EmployeeProfile.STATUS_PENDING)
        self.assertEqual(EmployeeFaceSample.objects.filter(person=prof).count(), 5)

        # Admin logs in, approves, updates email, and deletes cleanly
        self.client.post("/AdminLoginCheck/", {"loginid": "admin", "pswd": "admin"})
        app_resp = self.client.post(
            "/api/persons/approve/",
            {"employee_id": "EMP-SELF-1", "decision": "approved"},
        )
        self.assertEqual(app_resp.status_code, 200)
        prof.refresh_from_db()
        self.assertEqual(prof.approval_status, EmployeeProfile.STATUS_APPROVED)
        self.assertTrue(prof.is_enrolled)

        upd_resp = self.client.post(
            "/api/persons/update/",
            {
                "orig_employee_id": "EMP-SELF-1",
                "employee_id": "EMP-SELF-1",
                "full_name": "Aman Updated",
                "email": "aman.updated@company.com",
                "department": "Platform Eng",
                "approval_status": "approved",
            },
        )
        self.assertEqual(upd_resp.status_code, 200)
        prof.refresh_from_db()
        self.assertEqual(prof.email, "aman.updated@company.com")
        self.assertEqual(prof.full_name, "Aman Updated")

        del_resp = self.client.post("/api/persons/delete/", {"employee_id": "EMP-SELF-1"})
        self.assertEqual(del_resp.status_code, 200)
        self.assertEqual(EmployeeProfile.objects.filter(employee_id="EMP-SELF-1").count(), 0)
        self.assertEqual(EmployeeFaceSample.objects.count(), 0)

    def test_delete_person_clears_alerts_and_dismiss_alerts_api(self):
        self.client.post("/AdminLoginCheck/", {"loginid": "admin", "pswd": "admin"})
        record_person_detection(
            {
                "camera_id": "CAM-01",
                "employee_id": "PERSON-99",
                "full_name": "Person 99",
                "source_type": "webcam",
                "dominant_emotion": "fearful",
                "stress_category": STRESS_HIGH,
                "confidence_score": 0.72,
                "is_alert_triggered": True,
                "sustained_seconds": 35.0,
            }
        )
        # Alert visible before delete
        logs_before = self.client.get("/api/stress-logs/").json()
        self.assertEqual(len(logs_before["recent_alerts"]), 1)

        # Dismiss alert clears banner while keeping historical count
        dis = self.client.post("/api/alerts/dismiss/", {"employee_id": "PERSON-99"})
        self.assertEqual(dis.status_code, 200)
        logs_after_dis = self.client.get("/api/stress-logs/").json()
        self.assertEqual(len(logs_after_dis["recent_alerts"]), 0)

        # Delete person removes all StressDetectionLogs for that person
        self.client.post("/api/persons/delete/", {"employee_id": "PERSON-99"})
        self.assertEqual(StressDetectionLog.objects.filter(employee_id="PERSON-99").count(), 0)

    def test_dotenv_smtp_direct_send_with_subject_description_and_signature(self):
        cfg = load_email_env_config()
        self.assertIn("ADMIN_EMAIL", open(Path(DEFAULT_TEST_DIR).parent.parent / ".env").read())
        self.assertIn("Stress Detection in IT Professionals", cfg["signature"])

        fake_env = {
            "admin_email": "admin.test@gmail.com",
            "admin_app_password": "mock-smtp-test-token",
            "ceo_email": "ceo.test@company.com",
            "email_host": "smtp.gmail.com",
            "email_port": 587,
            "email_use_tls": True,
            "signature": "Best Regards,\nTest Admin Signature",
            "configured": True,
        }
        mock_smtp_instance = MagicMock()
        mock_smtp_cm = MagicMock()
        mock_smtp_cm.__enter__.return_value = mock_smtp_instance

        with patch("admins.reporting.load_email_env_config", return_value=fake_env), patch(
            "admins.reporting.smtplib.SMTP", return_value=mock_smtp_cm
        ) as mock_smtp_cls:
            action = send_ceo_report(
                ceo_email="",
                custom_subject="EOD CEO Briefing",
                custom_note="All teams reviewed.",
            )

        mock_smtp_cls.assert_called_once_with("smtp.gmail.com", 587, timeout=20)
        mock_smtp_instance.starttls.assert_called_once()
        mock_smtp_instance.login.assert_called_once_with(
            "admin.test@gmail.com", "mock-smtp-test-token"
        )
        sent_msg = mock_smtp_instance.send_message.call_args[0][0]
        self.assertEqual(sent_msg["Subject"], "EOD CEO Briefing")
        self.assertEqual(sent_msg["To"], "ceo.test@company.com")
        self.assertEqual(sent_msg["From"], "admin.test@gmail.com")
        self.assertIn("Test Admin Signature", action.message_body)
        self.assertIn("Sent directly via SMTP", action.delivery_status)

    def test_eod_schedule_time_window_and_reporting_filter(self):
        self.assertTrue(is_within_time_window(dt_time(18, 0), dt_time(17, 30), dt_time(18, 30)))
        self.assertFalse(is_within_time_window(dt_time(16, 0), dt_time(17, 30), dt_time(18, 30)))
        # Overnight window support
        self.assertTrue(is_within_time_window(dt_time(23, 30), dt_time(22, 0), dt_time(2, 0)))

        self.client.post("/AdminLoginCheck/", {"loginid": "admin", "pswd": "admin"})
        save_resp = self.client.post(
            "/api/schedule/save/",
            {
                "schedule_mode": "scheduled",
                "start_time": "17:30",
                "end_time": "18:30",
                "source_type": "webcam",
                "stream_url": "0",
                "camera_id": "CAM-EOD",
                "auto_capture_enabled": "1",
                "auto_send_ceo": "1",
                "ceo_email": "ceo@company.com",
                "auto_ceo_report_time": "18:35",
            },
        )
        self.assertEqual(save_resp.status_code, 200)
        self.assertEqual(save_resp.json()["start_time"], "17:30")
        self.assertEqual(save_resp.json()["end_time"], "18:30")

        st_resp = self.client.get("/api/schedule/status/")
        self.assertEqual(st_resp.status_code, 200)
        self.assertTrue(st_resp.json()["configured"])

        record_person_detection(
            {
                "camera_id": "CAM-EOD",
                "employee_id": "EMP-EOD",
                "full_name": "EOD Person",
                "source_type": "webcam",
                "dominant_emotion": "neutral",
                "stress_category": STRESS_LOW,
                "confidence_score": 0.85,
            }
        )
        today = timezone.localdate()
        tw = get_time_window_logs(today, dt_time(0, 0), dt_time(23, 59, 59))
        self.assertGreaterEqual(tw["total_events"], 1)

        rep_resp = self.client.get(
            f"/AdminReports/?date={today.isoformat()}&start_time=00:00&end_time=23:59"
        )
        self.assertEqual(rep_resp.status_code, 200)
        self.assertContains(rep_resp, "Scheduled Time-Window Capture Report")

    def test_cnn_inference_on_dataset_sample(self):
        happy_dir = Path(DEFAULT_TEST_DIR) / "happy"
        sample = next(happy_dir.iterdir())
        engine = EmotionStressInferenceEngine.get_instance()
        result = engine.analyze_image_file(str(sample))
        self.assertTrue(result["face_detected"])
        self.assertGreater(result["confidence"], 0.0)
