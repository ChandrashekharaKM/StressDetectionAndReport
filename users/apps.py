import sys
import threading

from django.apps import AppConfig


class UsersConfig(AppConfig):
    name = "users"

    def ready(self):
        # Pre-load CNN and FaceNet models in a background thread when running the server
        # so both live camera and photo identification run immediately.
        if "runserver" in sys.argv:
            def _warm():
                try:
                    from ml_engine.face_identity import _get_facenet_model
                    from ml_engine.model_pipeline import EmotionStressInferenceEngine
                    from streaming.eod_scheduler import start_eod_scheduler

                    EmotionStressInferenceEngine.get_instance()._ensure_loaded()
                    _get_facenet_model()
                    start_eod_scheduler()
                except Exception as exc:
                    print(f"[Warmup] Deferred model warmup note: {exc}")

            threading.Thread(target=_warm, daemon=True).start()
