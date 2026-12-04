"""Non-blocking image expression, face identification, and stress detection helper."""
import os
from typing import Any, Dict, Optional

from django.conf import settings

from ml_engine.face_identity import FaceIdentityMatcher
from ml_engine.model_pipeline import EmotionStressInferenceEngine


class ImageExpressionDetect:
    def getExpressionDetails(
        self,
        imagepath: str,
        identity_matcher: Optional[FaceIdentityMatcher] = None,
    ) -> Dict[str, Any]:
        filepath = os.path.join(settings.MEDIA_ROOT, imagepath)
        annotated_dir = os.path.join(settings.MEDIA_ROOT, "annotated")
        annotated_path = os.path.join(annotated_dir, os.path.basename(imagepath))

        engine = EmotionStressInferenceEngine.get_instance()
        result = engine.analyze_image_file(
            image_path=filepath,
            save_annotated_path=annotated_path,
            identity_matcher=identity_matcher,
        )
        result["annotated_url"] = f"{settings.MEDIA_URL}annotated/{os.path.basename(imagepath)}"
        return result

    def getExpression(self, imagepath: str) -> str:
        result = self.getExpressionDetails(imagepath)
        emotion = result.get("emotion") or "unknown"
        stress = result.get("stress_level") or "Unknown"
        conf_pct = float(result.get("confidence", 0.0)) * 100.0
        return f"{emotion} ({conf_pct:.1f}%) - {stress}"
