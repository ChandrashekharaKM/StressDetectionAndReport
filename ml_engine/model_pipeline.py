"""CNN training, evaluation, and OpenCV face-crop stress inference pipeline."""
import os
from pathlib import Path
import threading
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from ml_engine.face_identity import FaceIdentityMatcher, compute_face_embedding
from ml_engine.stress_mapping import (
    EMOTION_LABELS,
    STRESS_BGR_COLORS,
    STRESS_HIGH,
    STRESS_LOW,
    TemporalStressSmoother,
    map_emotion_to_stress,
)

BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_MODEL_PATH = BASE_DIR / "model.h5"
DEFAULT_CASCADE_PATH = BASE_DIR / "haarcascade_frontalface_default.xml"
DEFAULT_TRAIN_DIR = BASE_DIR / "data" / "train"
DEFAULT_TEST_DIR = BASE_DIR / "data" / "test"


def _ensure_keras_home() -> None:
    """Point KERAS_HOME inside the project if not configured so Keras writes safely."""
    if "KERAS_HOME" not in os.environ:
        keras_dir = BASE_DIR / ".keras"
        keras_dir.mkdir(parents=True, exist_ok=True)
        os.environ["KERAS_HOME"] = str(keras_dir)
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")


def build_emotion_cnn(num_classes: int = len(EMOTION_LABELS)):
    """Build the 48x48 grayscale CNN compatible with the project's model.h5 weights."""
    _ensure_keras_home()
    import tensorflow as tf

    model = tf.keras.Sequential(
        [
            tf.keras.layers.Input(shape=(48, 48, 1)),
            tf.keras.layers.Conv2D(32, kernel_size=(3, 3), activation="relu"),
            tf.keras.layers.Conv2D(64, kernel_size=(3, 3), activation="relu"),
            tf.keras.layers.MaxPooling2D(pool_size=(2, 2)),
            tf.keras.layers.Dropout(0.25),
            tf.keras.layers.Conv2D(128, kernel_size=(3, 3), activation="relu"),
            tf.keras.layers.MaxPooling2D(pool_size=(2, 2)),
            tf.keras.layers.Conv2D(128, kernel_size=(3, 3), activation="relu"),
            tf.keras.layers.MaxPooling2D(pool_size=(2, 2)),
            tf.keras.layers.Dropout(0.25),
            tf.keras.layers.Flatten(),
            tf.keras.layers.Dense(1024, activation="relu"),
            tf.keras.layers.Dropout(0.5),
            tf.keras.layers.Dense(num_classes, activation="softmax"),
        ]
    )
    return model


def train_emotion_model(
    train_dir: Path = DEFAULT_TRAIN_DIR,
    val_dir: Path = DEFAULT_TEST_DIR,
    weights_output: Path = DEFAULT_MODEL_PATH,
    epochs: int = 25,
    batch_size: int = 64,
    learning_rate: float = 1e-4,
):
    """Train the 7-class facial expression CNN on the dataset folders and save weights."""
    _ensure_keras_home()
    import tensorflow as tf

    train_ds = tf.keras.utils.image_dataset_from_directory(
        str(train_dir),
        labels="inferred",
        label_mode="categorical",
        class_names=list(EMOTION_LABELS),
        color_mode="grayscale",
        batch_size=batch_size,
        image_size=(48, 48),
        shuffle=True,
    )
    val_ds = tf.keras.utils.image_dataset_from_directory(
        str(val_dir),
        labels="inferred",
        label_mode="categorical",
        class_names=list(EMOTION_LABELS),
        color_mode="grayscale",
        batch_size=batch_size,
        image_size=(48, 48),
        shuffle=False,
    )

    rescale = tf.keras.layers.Rescaling(1.0 / 255.0)
    augment = tf.keras.Sequential(
        [
            tf.keras.layers.RandomFlip("horizontal"),
            tf.keras.layers.RandomRotation(0.05),
        ]
    )

    autotune = tf.data.AUTOTUNE
    train_ds = train_ds.map(
        lambda x, y: (augment(rescale(x), training=True), y),
        num_parallel_calls=autotune,
    ).prefetch(autotune)
    val_ds = val_ds.map(
        lambda x, y: (rescale(x), y),
        num_parallel_calls=autotune,
    ).prefetch(autotune)

    model = build_emotion_cnn(num_classes=len(EMOTION_LABELS))
    model.compile(
        loss="categorical_crossentropy",
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        metrics=["accuracy"],
    )

    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_accuracy", patience=5, restore_best_weights=True
        ),
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(weights_output),
            monitor="val_accuracy",
            save_best_only=True,
            save_weights_only=True,
        ),
    ]

    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=epochs,
        callbacks=callbacks,
    )
    model.save_weights(str(weights_output))
    return model, history


def evaluate_emotion_model(
    val_dir: Path = DEFAULT_TEST_DIR,
    weights_path: Path = DEFAULT_MODEL_PATH,
    batch_size: int = 64,
) -> Dict[str, Any]:
    """Evaluate saved model weights on the test folder and return accuracy metrics."""
    _ensure_keras_home()
    import tensorflow as tf
    from sklearn.metrics import classification_report, confusion_matrix

    val_ds = tf.keras.utils.image_dataset_from_directory(
        str(val_dir),
        labels="inferred",
        label_mode="int",
        class_names=list(EMOTION_LABELS),
        color_mode="grayscale",
        batch_size=batch_size,
        image_size=(48, 48),
        shuffle=False,
    )
    rescale = tf.keras.layers.Rescaling(1.0 / 255.0)
    val_scaled = val_ds.map(lambda x, y: (rescale(x), y))

    model = build_emotion_cnn(num_classes=len(EMOTION_LABELS))
    model.load_weights(str(weights_path))

    y_true: List[int] = []
    y_pred: List[int] = []
    for batch_x, batch_y in val_scaled:
        probs = model.predict(batch_x, verbose=0)
        y_true.extend(batch_y.numpy().tolist())
        y_pred.extend(np.argmax(probs, axis=1).tolist())

    accuracy = float(np.mean(np.array(y_true) == np.array(y_pred)))
    cm = confusion_matrix(y_true, y_pred).tolist()
    report = classification_report(
        y_true, y_pred, target_names=list(EMOTION_LABELS), output_dict=True
    )
    return {"accuracy": accuracy, "confusion_matrix": cm, "classification_report": report}


class EmotionStressInferenceEngine:
    """Thread-safe OpenCV face detector + Keras CNN emotion & stress predictor."""

    _instance: Optional["EmotionStressInferenceEngine"] = None
    _init_lock = threading.Lock()

    def __init__(
        self,
        weights_path: Path = DEFAULT_MODEL_PATH,
        cascade_path: Path = DEFAULT_CASCADE_PATH,
    ) -> None:
        self.weights_path = Path(weights_path)
        self.cascade_path = Path(cascade_path)
        self._predict_lock = threading.Lock()
        self._model = None
        self._face_cascade = None

    @classmethod
    def get_instance(cls) -> "EmotionStressInferenceEngine":
        if cls._instance is None:
            with cls._init_lock:
                if cls._instance is None:
                    cls._instance = cls()
        return cls._instance

    def _ensure_loaded(self) -> None:
        if self._model is not None and self._face_cascade is not None:
            return
        with self._predict_lock:
            if self._face_cascade is None:
                if not self.cascade_path.exists():
                    fallback = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
                    cascade_file = fallback if fallback.exists() else self.cascade_path
                else:
                    cascade_file = self.cascade_path
                self._face_cascade = cv2.CascadeClassifier(str(cascade_file))
                if self._face_cascade.empty():
                    raise RuntimeError(f"Failed to load Haar Cascade from {cascade_file}")

            if self._model is None:
                if not self.weights_path.exists():
                    raise FileNotFoundError(
                        f"Trained weights not found at {self.weights_path}. "
                        "Run `python kerasmodel.py --mode train` first."
                    )
                model = build_emotion_cnn(num_classes=len(EMOTION_LABELS))
                model.load_weights(str(self.weights_path))
                self._model = model

    def detect_faces(self, gray_frame: np.ndarray) -> List[Tuple[int, int, int, int]]:
        """Detect face bounding boxes (x, y, w, h) sorted largest-first."""
        self._ensure_loaded()
        faces = self._face_cascade.detectMultiScale(
            gray_frame,
            scaleFactor=1.2,
            minNeighbors=5,
            minSize=(36, 36),
        )
        if len(faces) == 0:
            return []
        box_list = [(int(x), int(y), int(w), int(h)) for (x, y, w, h) in faces]
        box_list.sort(key=lambda b: b[2] * b[3], reverse=True)
        return box_list

    def predict_face_crop(self, gray_roi: np.ndarray) -> Tuple[str, float, Dict[str, float]]:
        """Predict emotion label and softmax confidence from a grayscale face crop."""
        self._ensure_loaded()
        resized = cv2.resize(gray_roi, (48, 48), interpolation=cv2.INTER_AREA)
        tensor = resized.astype("float32") / 255.0
        tensor = np.expand_dims(np.expand_dims(tensor, axis=-1), axis=0)

        with self._predict_lock:
            probs = self._model.predict(tensor, verbose=0)[0]

        best_idx = int(np.argmax(probs))
        emotion = EMOTION_LABELS[best_idx]
        confidence = float(probs[best_idx])
        prob_map = {
            EMOTION_LABELS[i]: round(float(probs[i]), 4)
            for i in range(len(EMOTION_LABELS))
        }
        return emotion, confidence, prob_map

    def extract_primary_face_embedding(self, image_path: str) -> List[float]:
        """Detect the largest face in an image (or use full image fallback) and return its FaceNet embedding."""
        frame = cv2.imread(str(image_path))
        if frame is None:
            return []
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = self.detect_faces(gray)
        if faces:
            x, y, w, h = faces[0]
            roi = frame[y : y + h, x : x + w]
        else:
            roi = frame
        return compute_face_embedding(roi)

    def verify_single_face_bytes(self, image_bytes: bytes) -> Dict[str, Any]:
        """
        Verify a raw JPEG/PNG byte buffer contains a single clear face and return
        its cropped face embedding.
        """
        arr = np.frombuffer(image_bytes, dtype=np.uint8)
        frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if frame is None:
            return {"ok": False, "error": "Invalid image frame."}

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = self.detect_faces(gray)
        if not faces:
            return {"ok": False, "error": "No face detected. Keep your face centered and well-lit."}
        if len(faces) > 1:
            return {"ok": False, "error": "Multiple faces detected. Ensure only you are in frame."}

        x, y, w, h = faces[0]
        if w < 48 or h < 48:
            return {"ok": False, "error": "Face is too far from the camera. Please move closer."}

        roi = frame[y : y + h, x : x + w]
        emb = compute_face_embedding(roi)
        if not emb:
            return {"ok": False, "error": "Could not extract facial features."}

        return {
            "ok": True,
            "embedding": emb,
            "box": [x, y, w, h],
        }

    def analyze_frame(
        self,
        frame: np.ndarray,
        smoother: Optional[TemporalStressSmoother] = None,
        draw: bool = True,
        identity_matcher: Optional[FaceIdentityMatcher] = None,
        person_smoothers: Optional[Dict[str, TemporalStressSmoother]] = None,
        smoother_factory: Optional[Any] = None,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """
        Detect all faces, identify who is who without collisions, classify emotions,
        map to stress levels, and optionally annotate frame.
        """
        annotated = frame.copy() if draw else frame
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = self.detect_faces(gray)

        if not faces:
            if draw:
                cv2.putText(
                    annotated,
                    "No face detected - awaiting subject",
                    (16, 34),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (200, 200, 200),
                    2,
                    cv2.LINE_AA,
                )
            return annotated, {
                "face_detected": False,
                "faces_count": 0,
                "emotion": None,
                "stress_level": None,
                "confidence": 0.0,
                "raw_emotion": None,
                "raw_confidence": 0.0,
                "above_threshold": False,
                "sustained_high_stress_seconds": 0.0,
                "alert_triggered": False,
                "probabilities": {},
                "detections": [],
            }

        identities = (
            identity_matcher.match_faces_in_frame(frame, faces)
            if identity_matcher is not None
            else [
                {
                    "employee_id": f"PERSON-{i + 1:02d}",
                    "full_name": f"Person {i + 1}",
                    "email": "",
                    "is_enrolled": False,
                    "match_score": 1.0,
                }
                for i in range(len(faces))
            ]
        )

        detections: List[Dict[str, Any]] = []
        primary_result: Optional[Dict[str, Any]] = None
        any_alert_banner = None

        for idx, (x, y, w, h) in enumerate(faces):
            roi_gray = gray[y : y + h, x : x + w]
            if roi_gray.size == 0:
                continue
            raw_emotion, raw_conf, probs = self.predict_face_crop(roi_gray)
            ident = identities[idx]
            emp_id = ident["employee_id"]

            active_smoother = smoother if idx == 0 and person_smoothers is None else None
            if person_smoothers is not None:
                if emp_id not in person_smoothers and smoother_factory is not None:
                    person_smoothers[emp_id] = smoother_factory()
                active_smoother = person_smoothers.get(emp_id)

            if active_smoother is not None:
                smoothed = active_smoother.update(raw_emotion, raw_conf)
                display_emotion = smoothed.emotion
                display_stress = smoothed.stress_level
                display_conf = smoothed.confidence
                above_threshold = smoothed.above_threshold
                sustained_sec = smoothed.sustained_high_stress_seconds
                alert_triggered = smoothed.alert_triggered
                window_samples = smoothed.window_samples
            else:
                display_emotion = raw_emotion
                display_stress = map_emotion_to_stress(raw_emotion)
                display_conf = raw_conf
                above_threshold = True
                sustained_sec = 0.0
                alert_triggered = False
                window_samples = 1

            det_entry = {
                "employee_id": emp_id,
                "full_name": ident["full_name"],
                "email": ident.get("email", ""),
                "is_enrolled": ident.get("is_enrolled", False),
                "seen_frames": ident.get("seen_frames", 1),
                "match_score": ident.get("match_score", 1.0),
                "emotion": display_emotion,
                "stress_level": display_stress,
                "confidence": round(display_conf, 4),
                "raw_emotion": raw_emotion,
                "raw_confidence": round(raw_conf, 4),
                "above_threshold": above_threshold,
                "window_samples": window_samples,
                "sustained_high_stress_seconds": sustained_sec,
                "alert_triggered": alert_triggered,
                "probabilities": probs,
            }
            detections.append(det_entry)

            if alert_triggered and any_alert_banner is None:
                any_alert_banner = (
                    f"ALERT: {ident['full_name']} SUSTAINED HIGH STRESS ({sustained_sec:.1f}s)"
                )

            if primary_result is None:
                primary_result = {
                    "face_detected": True,
                    "faces_count": len(faces),
                    **det_entry,
                    "detections": detections,
                }

            if draw:
                color = STRESS_BGR_COLORS.get(display_stress, (255, 255, 255))
                cv2.rectangle(annotated, (x, y), (x + w, y + h), color, 2)

                label = (
                    f"{ident['full_name']} | {display_emotion.title()} "
                    f"({display_conf * 100:.0f}%) | {display_stress}"
                )
                label_y = max(24, y - 10)
                (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)
                cv2.rectangle(
                    annotated,
                    (x, max(0, label_y - th - 8)),
                    (x + tw + 10, label_y + 4),
                    color,
                    -1,
                )
                cv2.putText(
                    annotated,
                    label,
                    (x + 5, label_y - 2),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (255, 255, 255),
                    2,
                    cv2.LINE_AA,
                )

        if primary_result is None:
            return annotated, {
                "face_detected": False,
                "faces_count": 0,
                "emotion": None,
                "stress_level": None,
                "confidence": 0.0,
                "raw_emotion": None,
                "raw_confidence": 0.0,
                "above_threshold": False,
                "sustained_high_stress_seconds": 0.0,
                "alert_triggered": False,
                "probabilities": {},
                "detections": [],
            }

        primary_result["detections"] = detections
        if draw and any_alert_banner:
            cv2.rectangle(annotated, (0, 0), (annotated.shape[1], 38), (30, 30, 220), -1)
            cv2.putText(
                annotated,
                any_alert_banner,
                (14, 26),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )

        return annotated, primary_result

    def analyze_image_file(
        self,
        image_path: str,
        save_annotated_path: Optional[str] = None,
        identity_matcher: Optional[FaceIdentityMatcher] = None,
    ) -> Dict[str, Any]:
        """Run non-blocking face identification + emotion + stress inference on an image file."""
        frame = cv2.imread(str(image_path))
        if frame is None:
            raise ValueError(f"Unable to read image file: {image_path}")

        annotated, result = self.analyze_frame(
            frame,
            smoother=None,
            draw=True,
            identity_matcher=identity_matcher,
        )

        # Fallback: if Haar cascade finds no face on a pre-cropped 48x48 dataset image,
        # classify the whole grayscale image directly.
        if not result["face_detected"]:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            emotion, conf, probs = self.predict_face_crop(gray)
            stress = map_emotion_to_stress(emotion)
            ident = {"employee_id": "PERSON-01", "full_name": "Person 1", "is_enrolled": False, "match_score": 0.0}
            if identity_matcher is not None:
                matched = identity_matcher.match_faces_in_frame(
                    frame, [(0, 0, frame.shape[1], frame.shape[0])]
                )
                if matched:
                    ident = matched[0]
            color = STRESS_BGR_COLORS.get(stress, (255, 255, 255))
            cv2.putText(
                annotated,
                f"{ident['full_name']} | {emotion.title()} ({conf * 100:.1f}%) | {stress}",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                color,
                2,
                cv2.LINE_AA,
            )
            result = {
                "face_detected": True,
                "faces_count": 1,
                "employee_id": ident["employee_id"],
                "full_name": ident["full_name"],
                "email": ident.get("email", ""),
                "is_enrolled": ident.get("is_enrolled", False),
                "match_score": ident.get("match_score", 0.0),
                "emotion": emotion,
                "stress_level": stress,
                "confidence": round(conf, 4),
                "raw_emotion": emotion,
                "raw_confidence": round(conf, 4),
                "above_threshold": True,
                "window_samples": 1,
                "sustained_high_stress_seconds": 0.0,
                "alert_triggered": False,
                "probabilities": probs,
            }

        if save_annotated_path:
            out_path = Path(save_annotated_path)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(out_path), annotated)

        return result
