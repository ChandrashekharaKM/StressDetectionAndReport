"""Emotion-to-stress mapping and temporal smoothing for IT workplace stress detection."""
from collections import deque
from dataclasses import dataclass
import time
from typing import Deque, Dict, Optional, Tuple

EMOTION_LABELS = (
    "angry",
    "disgusted",
    "fearful",
    "happy",
    "neutral",
    "sad",
    "surprised",
)

STRESS_HIGH = "High Stress"
STRESS_MODERATE = "Moderate / Mild Stress"
STRESS_LOW = "Low / No Stress (Normal)"

EMOTION_TO_STRESS: Dict[str, str] = {
    "angry": STRESS_HIGH,
    "fearful": STRESS_HIGH,
    "disgusted": STRESS_HIGH,
    "sad": STRESS_MODERATE,
    "surprised": STRESS_MODERATE,
    "happy": STRESS_LOW,
    "neutral": STRESS_LOW,
}

# BGR colors for OpenCV frame annotations
STRESS_BGR_COLORS: Dict[str, Tuple[int, int, int]] = {
    STRESS_HIGH: (48, 59, 255),       # Red
    STRESS_MODERATE: (0, 165, 255),   # Orange / Amber
    STRESS_LOW: (76, 175, 80),        # Green
}


def map_emotion_to_stress(emotion: str) -> str:
    """Map one of the 7 facial expression labels to an IT workplace stress level."""
    return EMOTION_TO_STRESS.get(emotion.strip().lower(), STRESS_MODERATE)


@dataclass
class FramePrediction:
    emotion: str
    stress_level: str
    confidence: float
    timestamp: float


@dataclass
class SmoothedStressState:
    emotion: str
    stress_level: str
    confidence: float
    raw_emotion: str
    raw_confidence: float
    above_threshold: bool
    window_samples: int
    sustained_high_stress_seconds: float
    alert_triggered: bool


class TemporalStressSmoother:
    """
    Smooths emotion and stress predictions across a rolling window of frames.

    Predictions below `confidence_threshold` are ignored when updating the smoothed
    state so brief ambiguous frames or single-frame spikes (such as a sudden
    `surprised` look) do not falsely trigger alerts.
    """

    def __init__(
        self,
        window_size: int = 15,
        confidence_threshold: float = 0.45,
        alert_duration_seconds: float = 8.0,
    ) -> None:
        self.window_size = max(1, int(window_size))
        self.confidence_threshold = float(confidence_threshold)
        self.alert_duration_seconds = float(alert_duration_seconds)
        self._history: Deque[FramePrediction] = deque(maxlen=self.window_size)
        self._last_valid_emotion: str = "neutral"
        self._last_valid_stress: str = STRESS_LOW
        self._last_valid_confidence: float = 0.0
        self._high_stress_started_at: Optional[float] = None

    def update(
        self,
        emotion: str,
        confidence: float,
        now: Optional[float] = None,
    ) -> SmoothedStressState:
        """Record a new frame prediction and return the temporally smoothed state."""
        ts = time.monotonic() if now is None else float(now)
        norm_emotion = emotion.strip().lower()
        conf = max(0.0, min(1.0, float(confidence)))
        above_threshold = conf >= self.confidence_threshold

        if above_threshold:
            stress = map_emotion_to_stress(norm_emotion)
            self._history.append(
                FramePrediction(
                    emotion=norm_emotion,
                    stress_level=stress,
                    confidence=conf,
                    timestamp=ts,
                )
            )
            smoothed_emotion, smoothed_stress, smoothed_conf = self._aggregate_window()
            self._last_valid_emotion = smoothed_emotion
            self._last_valid_stress = smoothed_stress
            self._last_valid_confidence = smoothed_conf
        else:
            smoothed_emotion = self._last_valid_emotion
            smoothed_stress = self._last_valid_stress
            smoothed_conf = self._last_valid_confidence

        if smoothed_stress == STRESS_HIGH and len(self._history) > 0:
            if self._high_stress_started_at is None:
                self._high_stress_started_at = ts
            sustained = max(0.0, ts - self._high_stress_started_at)
        else:
            self._high_stress_started_at = None
            sustained = 0.0

        alert_triggered = sustained >= self.alert_duration_seconds

        return SmoothedStressState(
            emotion=smoothed_emotion,
            stress_level=smoothed_stress,
            confidence=smoothed_conf,
            raw_emotion=norm_emotion,
            raw_confidence=conf,
            above_threshold=above_threshold,
            window_samples=len(self._history),
            sustained_high_stress_seconds=round(sustained, 2),
            alert_triggered=alert_triggered,
        )

    def _aggregate_window(self) -> Tuple[str, str, float]:
        """Compute confidence-weighted dominant emotion and stress level over the window."""
        if not self._history:
            return "neutral", STRESS_LOW, 0.0

        stress_scores: Dict[str, float] = {}
        emotion_scores: Dict[str, float] = {}
        emotion_counts: Dict[str, int] = {}

        for item in self._history:
            stress_scores[item.stress_level] = stress_scores.get(item.stress_level, 0.0) + item.confidence
            emotion_scores[item.emotion] = emotion_scores.get(item.emotion, 0.0) + item.confidence
            emotion_counts[item.emotion] = emotion_counts.get(item.emotion, 0) + 1

        dominant_stress = max(stress_scores.items(), key=lambda kv: kv[1])[0]

        # Pick the dominant emotion belonging to the winning stress level so emotion and
        # stress category remain consistent in UI and logs.
        candidates = [
            (emo, score)
            for emo, score in emotion_scores.items()
            if map_emotion_to_stress(emo) == dominant_stress
        ]
        if candidates:
            dominant_emotion = max(candidates, key=lambda kv: kv[1])[0]
        else:
            dominant_emotion = max(emotion_scores.items(), key=lambda kv: kv[1])[0]

        avg_conf = emotion_scores[dominant_emotion] / max(1, emotion_counts[dominant_emotion])
        return dominant_emotion, dominant_stress, round(avg_conf, 4)

    def reset(self) -> None:
        self._history.clear()
        self._last_valid_emotion = "neutral"
        self._last_valid_stress = STRESS_LOW
        self._last_valid_confidence = 0.0
        self._high_stress_started_at = None
