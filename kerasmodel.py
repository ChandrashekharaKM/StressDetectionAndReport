"""CLI entrypoint for training, evaluating, or running desktop webcam stress detection."""
import argparse
import os
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

from ml_engine.model_pipeline import (
    DEFAULT_MODEL_PATH,
    DEFAULT_TEST_DIR,
    DEFAULT_TRAIN_DIR,
    EmotionStressInferenceEngine,
    evaluate_emotion_model,
    train_emotion_model,
)
from ml_engine.stress_mapping import TemporalStressSmoother


def run_desktop_display(source: str = "0") -> None:
    """Run local OpenCV preview window (for CLI testing outside the web app)."""
    import cv2

    cap_source = int(source) if source.isdigit() else source
    engine = EmotionStressInferenceEngine.get_instance()
    smoother = TemporalStressSmoother(window_size=15, confidence_threshold=0.45, alert_duration_seconds=8.0)

    cap = cv2.VideoCapture(cap_source)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video source: {source}")

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            annotated, _ = engine.analyze_frame(frame, smoother=smoother, draw=True)
            cv2.imshow("Stress Detection in IT Professionals (Press Q to Exit)", annotated)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()


def main() -> None:
    parser = argparse.ArgumentParser(description="Facial Expression Stress Detection CNN Pipeline")
    parser.add_argument("--mode", choices=["train", "evaluate", "display"], default="display")
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--source", type=str, default="0", help="Webcam index (0) or RTSP/HTTP URL")
    parser.add_argument("--weights", type=str, default=str(DEFAULT_MODEL_PATH))
    args = parser.parse_args()

    if args.mode == "train":
        _, history = train_emotion_model(
            train_dir=DEFAULT_TRAIN_DIR,
            val_dir=DEFAULT_TEST_DIR,
            weights_output=Path(args.weights),
            epochs=args.epochs,
            batch_size=args.batch_size,
        )
        best_val = max(history.history.get("val_accuracy", [0.0]))
        print(f"Training complete. Best val_accuracy={best_val:.4f}. Saved weights to {args.weights}")
    elif args.mode == "evaluate":
        metrics = evaluate_emotion_model(val_dir=DEFAULT_TEST_DIR, weights_path=Path(args.weights))
        print(f"Test accuracy: {metrics['accuracy']:.4%}")
    else:
        run_desktop_display(source=args.source)


if __name__ == "__main__":
    main()
