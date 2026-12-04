from django.contrib import admin

from .models import (
    AdminActionLog,
    CameraSourceConfig,
    CaptureScheduleConfig,
    DailyPersonStressSummary,
    EmployeeFaceSample,
    EmployeeProfile,
    StressDetectionLog,
    UserImagePredictinModel,
    UserRegistrationModel,
)

admin.site.register(UserRegistrationModel)
admin.site.register(UserImagePredictinModel)
admin.site.register(CameraSourceConfig)
admin.site.register(CaptureScheduleConfig)
admin.site.register(EmployeeProfile)
admin.site.register(EmployeeFaceSample)
admin.site.register(DailyPersonStressSummary)
admin.site.register(StressDetectionLog)
admin.site.register(AdminActionLog)
