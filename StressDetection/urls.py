from django.conf import settings
from django.contrib import admin
from django.contrib.staticfiles.urls import static, staticfiles_urlpatterns
from django.urls import path

from StressDetection import views as mainView
from admins import views as admins
from users import views as usr

urlpatterns = [
    path('admin/', admin.site.urls),
    path("", mainView.index, name="index"),
    path("index/", mainView.index, name="index"),
    path("logout/", mainView.logout, name="logout"),
    path("AdminLogin/", mainView.AdminLogin, name="AdminLogin"),
    path("UserLogin/", mainView.UserLogin, name="UserLogin"),
    path("UserRegister/", mainView.UserRegister, name="UserRegister"),

    ### Employee Self-Registration & 0-100% Biometric Verification (Public)
    path("EmployeeRegister/", usr.EmployeeRegister, name="EmployeeRegister"),
    path("EmployeeRegisterSubmit/", usr.EmployeeRegisterSubmit, name="EmployeeRegisterSubmit"),
    path("api/employee/verify-face-step/", usr.verify_employee_face_step, name="verify_employee_face_step"),

    ### Admin Authentication & Executive Portal
    path("AdminLoginCheck/", admins.AdminLoginCheck, name="AdminLoginCheck"),
    path("AdminHome/", admins.AdminHome, name="AdminHome"),
    path("AdminDashboard/", admins.admin_analytics_dashboard, name="AdminDashboard"),
    path("AdminReports/", admins.admin_reports_view, name="AdminReports"),
    path("AdminPersons/", admins.admin_persons_view, name="AdminPersons"),
    path("api/persons/enroll/", admins.enroll_person_api, name="enroll_person_api"),
    path("api/persons/approve/", admins.approve_person_api, name="approve_person_api"),
    path("api/persons/update/", admins.update_person_api, name="update_person_api"),
    path("api/persons/delete/", admins.delete_person_api, name="delete_person_api"),
    path("api/persons/purge-guests/", admins.purge_guests_api, name="purge_guests_api"),
    path("api/alerts/dismiss/", admins.dismiss_alerts_api, name="dismiss_alerts_api"),
    path("ViewRegisteredUsers/", admins.ViewRegisteredUsers, name="ViewRegisteredUsers"),
    path("AdminActivaUsers/", admins.AdminActivaUsers, name="AdminActivaUsers"),
    path("AdminStressDetected/", admins.AdminStressDetected, name="AdminStressDetected"),
    path("AdminKNNResults/", admins.AdminKNNResults, name="AdminKNNResults"),

    ### Live Camera & CCTV Streaming Views / APIs (Admin Protected)
    path("LiveMonitoring/", usr.live_monitoring, name="LiveMonitoring"),
    path("UserLiveCameDetect/", usr.UserLiveCameDetect, name="UserLiveCameDetect"),
    path("UserKerasModel/", usr.UserKerasModel, name="UserKerasModel"),
    path("UploadImageForm/", usr.UploadImageForm, name="UploadImageForm"),
    path("UploadImageAction/", usr.UploadImageAction, name="UploadImageAction"),
    path("UserEmotionsDetect/", usr.UserEmotionsDetect, name="UserEmotionsDetect"),
    path("UserKnnResults/", usr.UserKnnResults, name="UserKnnResults"),
    path("video_feed/", usr.video_feed, name="video_feed"),
    path("stop_video_feed/", usr.stop_video_feed, name="stop_video_feed"),
    path("api/stream-status/", usr.stream_status_api, name="stream_status_api"),
    path("api/camera-sources/save/", usr.save_camera_source, name="save_camera_source"),
    path("api/schedule/save/", usr.save_capture_schedule_api, name="save_capture_schedule_api"),
    path("api/schedule/status/", usr.schedule_status_api, name="schedule_status_api"),

    ### Reporting, Export, Messaging & Identity APIs (Admin Protected)
    path("api/stress-logs/", admins.stress_logs_api, name="stress_logs_api"),
    path("api/export-excel/", admins.export_excel_report, name="export_excel_report"),
    path("api/send-ceo-report/", admins.send_ceo_report_api, name="send_ceo_report_api"),
    path("api/send-person-message/", admins.send_person_message_api, name="send_person_message_api"),
    path("api/daily-action/update/", admins.update_daily_action_api, name="update_daily_action_api"),
]

urlpatterns += staticfiles_urlpatterns()
urlpatterns += static(settings.MEDIA_URL, document_root=settings.MEDIA_ROOT)
