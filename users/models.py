from datetime import time as dt_time

from django.db import models
from django.db.models import Q


class UserRegistrationModel(models.Model):
    name = models.CharField(max_length=100)
    loginid = models.CharField(unique=True, max_length=100)
    password = models.CharField(max_length=100)
    mobile = models.CharField(unique=True, max_length=100)
    email = models.CharField(unique=True, max_length=100)
    locality = models.CharField(max_length=100)
    address = models.CharField(max_length=1000)
    city = models.CharField(max_length=100)
    state = models.CharField(max_length=100)
    status = models.CharField(max_length=100)

    def __str__(self):
        return self.loginid

    class Meta:
        db_table = "UserRegistrations"


class UserImagePredictinModel(models.Model):
    username = models.CharField(max_length=100)
    email = models.CharField(max_length=100)
    loginid = models.CharField(max_length=100)
    filename = models.CharField(max_length=100)
    emotions = models.CharField(max_length=100000)
    file = models.FileField(upload_to="files/")
    cdate = models.DateTimeField(auto_now_add=True)

    def __str__(self):
        return self.loginid

    class Meta:
        db_table = "UserImageEmotions"


class CameraSourceConfig(models.Model):
    SOURCE_WEBCAM = "webcam"
    SOURCE_CCTV = "cctv"
    SOURCE_CHOICES = (
        (SOURCE_WEBCAM, "Laptop Webcam"),
        (SOURCE_CCTV, "CCTV / IP Camera (RTSP/HTTP)"),
    )

    name = models.CharField(max_length=120)
    source_type = models.CharField(max_length=20, choices=SOURCE_CHOICES, default=SOURCE_WEBCAM)
    stream_url = models.CharField(max_length=500, default="0")
    camera_id = models.CharField(max_length=64, default="CAM-01")
    employee_id = models.CharField(max_length=64, blank=True, default="")
    is_active = models.BooleanField(default=True)
    created_at = models.DateTimeField(auto_now_add=True)

    def __str__(self):
        return f"{self.name} ({self.camera_id})"

    class Meta:
        db_table = "CameraSourceConfigs"
        ordering = ["-created_at"]


class EmployeeProfile(models.Model):
    STATUS_PENDING = "pending"
    STATUS_APPROVED = "approved"
    STATUS_REJECTED = "rejected"
    APPROVAL_CHOICES = (
        (STATUS_PENDING, "Pending Admin Approval"),
        (STATUS_APPROVED, "Approved"),
        (STATUS_REJECTED, "Rejected"),
    )

    employee_id = models.CharField(max_length=64, unique=True, db_index=True)
    full_name = models.CharField(max_length=120)
    email = models.EmailField(blank=True, default="", db_index=True)
    phone = models.CharField(max_length=32, blank=True, default="")
    department = models.CharField(max_length=100, blank=True, default="Engineering")
    designation = models.CharField(max_length=100, blank=True, default="IT Professional")
    face_image = models.ImageField(upload_to="employees/", blank=True, null=True)
    face_embedding = models.TextField(blank=True, default="")
    verification_score = models.FloatField(default=0.0)
    approval_status = models.CharField(
        max_length=20,
        choices=APPROVAL_CHOICES,
        default=STATUS_APPROVED,
        db_index=True,
    )
    registration_source = models.CharField(max_length=32, default="admin")  # admin | self | auto
    is_enrolled = models.BooleanField(default=True)
    created_at = models.DateTimeField(auto_now_add=True)

    def __str__(self):
        return f"{self.full_name} ({self.employee_id})"

    class Meta:
        db_table = "EmployeeProfiles"
        ordering = ["employee_id"]
        constraints = [
            models.UniqueConstraint(
                fields=["email"],
                condition=Q(email__gt=""),
                name="uniq_nonempty_employee_email",
            )
        ]


class EmployeeFaceSample(models.Model):
    """Stores every face photo captured during 0-100% verification or admin enrollment."""
    person = models.ForeignKey(
        EmployeeProfile,
        on_delete=models.CASCADE,
        related_name="face_samples",
    )
    image = models.ImageField(upload_to="employees/samples/")
    step_label = models.CharField(max_length=64, default="Verification Frame")
    match_score = models.FloatField(default=1.0)
    captured_at = models.DateTimeField(auto_now_add=True)

    def __str__(self):
        return f"{self.person.employee_id} - {self.step_label}"

    class Meta:
        db_table = "EmployeeFaceSamples"
        ordering = ["captured_at"]


class DailyPersonStressSummary(models.Model):
    person = models.ForeignKey(
        EmployeeProfile,
        on_delete=models.CASCADE,
        related_name="daily_summaries",
    )
    date = models.DateField(db_index=True)
    total_detections = models.IntegerField(default=0)
    high_stress_count = models.IntegerField(default=0)
    moderate_stress_count = models.IntegerField(default=0)
    low_stress_count = models.IntegerField(default=0)
    dominant_emotion = models.CharField(max_length=32, default="neutral")
    dominant_stress_category = models.CharField(max_length=64, default="Low / No Stress (Normal)")
    avg_confidence = models.FloatField(default=0.0)
    peak_sustained_seconds = models.FloatField(default=0.0)
    alert_count = models.IntegerField(default=0)
    emotion_breakdown = models.TextField(default="{}")
    action_taken = models.CharField(max_length=160, default="Monitoring")
    action_notes = models.TextField(blank=True, default="")
    last_camera_id = models.CharField(max_length=64, blank=True, default="CAM-01")
    last_updated = models.DateTimeField(auto_now=True)

    def __str__(self):
        return f"{self.person.employee_id} @ {self.date}: {self.dominant_stress_category}"

    class Meta:
        db_table = "DailyPersonStressSummaries"
        ordering = ["-date", "-high_stress_count", "person__employee_id"]
        constraints = [
            models.UniqueConstraint(
                fields=["person", "date"],
                name="uniq_person_daily_stress",
            )
        ]


class StressDetectionLog(models.Model):
    timestamp = models.DateTimeField(auto_now_add=True, db_index=True)
    camera_id = models.CharField(max_length=64, default="CAM-01", db_index=True)
    employee_id = models.CharField(max_length=64, default="PERSON-01", db_index=True)
    source_type = models.CharField(max_length=20, default="webcam")
    dominant_emotion = models.CharField(max_length=32)
    stress_category = models.CharField(max_length=64, db_index=True)
    confidence_score = models.FloatField(default=0.0)
    is_alert_triggered = models.BooleanField(default=False, db_index=True)
    alert_acknowledged = models.BooleanField(default=False, db_index=True)
    sustained_seconds = models.FloatField(default=0.0)

    def __str__(self):
        return f"[{self.timestamp}] {self.employee_id} - {self.dominant_emotion} ({self.stress_category})"

    class Meta:
        db_table = "StressDetectionLogs"
        ordering = ["-timestamp"]


class AdminActionLog(models.Model):
    timestamp = models.DateTimeField(auto_now_add=True, db_index=True)
    action_type = models.CharField(max_length=40, db_index=True)
    target_person = models.ForeignKey(
        EmployeeProfile,
        on_delete=models.SET_NULL,
        null=True,
        blank=True,
        related_name="admin_actions",
    )
    recipient = models.CharField(max_length=200, blank=True, default="")
    subject = models.CharField(max_length=200, blank=True, default="")
    message_body = models.TextField(blank=True, default="")
    delivery_status = models.CharField(max_length=120, default="Completed")
    performed_by = models.CharField(max_length=64, default="admin")

    def __str__(self):
        return f"[{self.timestamp}] {self.action_type} -> {self.recipient}"

    class Meta:
        db_table = "AdminActionLogs"
        ordering = ["-timestamp"]


class CaptureScheduleConfig(models.Model):
    MODE_ALWAYS = "always"
    MODE_SCHEDULED = "scheduled"
    MODE_CHOICES = (
        (MODE_ALWAYS, "Immediate / Manual"),
        (MODE_SCHEDULED, "Scheduled End-of-Day Window"),
    )

    name = models.CharField(max_length=120, default="End-of-Day Capture Schedule")
    schedule_mode = models.CharField(max_length=20, choices=MODE_CHOICES, default=MODE_SCHEDULED)
    start_time = models.TimeField(default=dt_time(17, 30))
    end_time = models.TimeField(default=dt_time(18, 30))
    source_type = models.CharField(max_length=20, default="webcam")
    stream_url = models.CharField(max_length=500, default="0")
    camera_id = models.CharField(max_length=64, default="CAM-EOD")
    auto_capture_enabled = models.BooleanField(default=False)
    auto_send_ceo = models.BooleanField(default=False)
    ceo_email = models.EmailField(blank=True, default="ceo@company.com")
    auto_ceo_report_time = models.TimeField(default=dt_time(18, 35))
    last_ceo_sent_date = models.DateField(null=True, blank=True)
    updated_at = models.DateTimeField(auto_now=True)

    def __str__(self):
        return f"{self.name} ({self.start_time.strftime('%H:%M')} - {self.end_time.strftime('%H:%M')})"

    class Meta:
        db_table = "CaptureScheduleConfigs"
