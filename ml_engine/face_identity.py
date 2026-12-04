"""FaceNet (InceptionResnetV1) face embedding and collision-free person identification."""
import json
import os
from pathlib import Path
import threading
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

BASE_DIR = Path(__file__).resolve().parent.parent
TORCH_CACHE_DIR = BASE_DIR / ".torch_cache"

_FACENET_LOCK = threading.Lock()
_FACENET_MODEL = None
_FACENET_FAILED = False


def _get_facenet_model():
    global _FACENET_MODEL, _FACENET_FAILED
    if _FACENET_MODEL is not None or _FACENET_FAILED:
        return _FACENET_MODEL
    with _FACENET_LOCK:
        if _FACENET_MODEL is not None or _FACENET_FAILED:
            return _FACENET_MODEL
        try:
            TORCH_CACHE_DIR.mkdir(parents=True, exist_ok=True)
            os.environ.setdefault("TORCH_HOME", str(TORCH_CACHE_DIR))
            from facenet_pytorch import InceptionResnetV1

            _FACENET_MODEL = InceptionResnetV1(pretrained="vggface2").eval()
        except Exception as exc:
            print(f"[FaceNet] Fallback to appearance descriptor: {exc}")
            _FACENET_FAILED = True
            _FACENET_MODEL = None
    return _FACENET_MODEL


def _fallback_appearance_embedding(face_img: np.ndarray) -> List[float]:
    gray = (
        cv2.cvtColor(face_img, cv2.COLOR_BGR2GRAY)
        if face_img.ndim == 3
        else face_img
    )
    resized = cv2.resize(gray, (64, 64), interpolation=cv2.INTER_AREA)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4))
    norm_img = clahe.apply(resized)
    center = norm_img[6:58, 6:58]
    small = cv2.resize(center, (16, 16), interpolation=cv2.INTER_AREA).astype("float32")
    vec = (small - np.mean(small)) / (np.std(small) + 1e-6)
    vec = vec.flatten()
    norm = float(np.linalg.norm(vec))
    if norm > 1e-8:
        vec = vec / norm
    return [round(float(v), 5) for v in vec.tolist()]


def compute_face_embedding(face_img: np.ndarray) -> List[float]:
    """
    Compute a 512-d L2-normalized FaceNet (vggface2) embedding from a BGR/RGB/Gray face crop.
    Falls back to a normalized grayscale descriptor only if FaceNet is unavailable.
    """
    if face_img is None or face_img.size == 0:
        return []

    model = _get_facenet_model()
    if model is not None:
        try:
            import torch

            if face_img.ndim == 2:
                rgb = cv2.cvtColor(face_img, cv2.COLOR_GRAY2RGB)
            else:
                rgb = cv2.cvtColor(face_img, cv2.COLOR_BGR2RGB)
            resized = cv2.resize(rgb, (160, 160), interpolation=cv2.INTER_AREA)
            tensor = torch.from_numpy(resized).permute(2, 0, 1).float()
            tensor = (tensor - 127.5) / 128.0
            with _FACENET_LOCK:
                with torch.no_grad():
                    emb = model(tensor.unsqueeze(0))[0]
                    emb = emb / (emb.norm() + 1e-8)
            return [round(float(v), 5) for v in emb.cpu().numpy().tolist()]
        except Exception as exc:
            print(f"[FaceNet] Inference error, using fallback: {exc}")

    return _fallback_appearance_embedding(face_img)


def cosine_similarity(vec_a: Sequence[float], vec_b: Sequence[float]) -> float:
    if not vec_a or not vec_b or len(vec_a) != len(vec_b):
        return 0.0
    a = np.asarray(vec_a, dtype="float32")
    b = np.asarray(vec_b, dtype="float32")
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom < 1e-8:
        return 0.0
    return float(np.dot(a, b) / denom)


def average_embeddings(embeddings: Sequence[Sequence[float]]) -> List[float]:
    """Compute an L2-normalized centroid embedding across multiple verified face captures."""
    valid = [np.asarray(e, dtype="float32") for e in embeddings if e]
    if not valid:
        return []
    dim = len(valid[0])
    aligned = [v for v in valid if len(v) == dim]
    if not aligned:
        return []
    mean_vec = np.mean(np.stack(aligned, axis=0), axis=0)
    norm = float(np.linalg.norm(mean_vec))
    if norm > 1e-8:
        mean_vec = mean_vec / norm
    return [round(float(v), 5) for v in mean_vec.tolist()]


def parse_embedding_json(raw: Optional[str]) -> List[float]:
    if not raw:
        return []
    try:
        data = json.loads(raw)
        if isinstance(data, list):
            return [float(x) for x in data]
    except Exception:
        pass
    return []


class FaceIdentityMatcher:
    """
    Identifies enrolled employees from face crops using FaceNet cosine similarity
    and guarantees collision-free assignment when multiple people appear in one frame.
    """

    def __init__(self, similarity_threshold: float = 0.50) -> None:
        self.similarity_threshold = similarity_threshold
        self._enrolled: List[Dict] = []
        self._session_tracks: List[Dict] = []
        self._next_guest_num = 1

    def load_profiles(self, profiles: Sequence[Dict]) -> None:
        loaded = []
        for p in profiles:
            emb = p.get("embedding") or []
            if isinstance(emb, str):
                emb = parse_embedding_json(emb)
            if emb:
                loaded.append(
                    {
                        "employee_id": p["employee_id"],
                        "full_name": p["full_name"],
                        "email": p.get("email", ""),
                        "embedding": emb,
                    }
                )
        self._enrolled = loaded

    def match_faces_in_frame(
        self,
        frame: np.ndarray,
        boxes: List[Tuple[int, int, int, int]],
    ) -> List[Dict]:
        """
        Match every detected face box in `frame` (BGR or grayscale) to a distinct person ID
        without collisions.
        """
        embeddings = []
        for (x, y, w, h) in boxes:
            roi = frame[y : y + h, x : x + w]
            embeddings.append(compute_face_embedding(roi))

        assigned: List[Optional[Dict]] = [None] * len(boxes)
        used_ids = set()

        if self._enrolled and embeddings:
            candidates = []
            for f_idx, emb in enumerate(embeddings):
                if not emb:
                    continue
                for prof in self._enrolled:
                    sim = cosine_similarity(emb, prof["embedding"])
                    if sim >= self.similarity_threshold:
                        candidates.append((sim, f_idx, prof))
            candidates.sort(key=lambda item: item[0], reverse=True)

            for sim, f_idx, prof in candidates:
                if assigned[f_idx] is not None or prof["employee_id"] in used_ids:
                    continue
                assigned[f_idx] = {
                    "employee_id": prof["employee_id"],
                    "full_name": prof["full_name"],
                    "email": prof["email"],
                    "is_enrolled": True,
                    "seen_frames": 1,
                    "match_score": round(sim, 3),
                }
                used_ids.add(prof["employee_id"])

        for f_idx, emb in enumerate(embeddings):
            if assigned[f_idx] is not None:
                continue
            bx, by, bw, bh = boxes[f_idx]
            cx, cy = bx + bw / 2.0, by + bh / 2.0

            best_track = None
            best_score = -1.0
            for tr in self._session_tracks:
                if tr["employee_id"] in used_ids:
                    continue
                sim = cosine_similarity(emb, tr["embedding"]) if emb and tr["embedding"] else 0.0
                dist = ((cx - tr["cx"]) ** 2 + (cy - tr["cy"]) ** 2) ** 0.5
                spatial_bonus = max(0.0, 1.0 - dist / 200.0) * 0.2
                score = sim + spatial_bonus
                if (sim >= 0.55 or dist < 85.0) and score > best_score:
                    best_score = score
                    best_track = tr

            if best_track is not None:
                best_track["cx"] = cx
                best_track["cy"] = cy
                best_track["seen_frames"] = best_track.get("seen_frames", 1) + 1
                if emb:
                    best_track["embedding"] = emb
                assigned[f_idx] = {
                    "employee_id": best_track["employee_id"],
                    "full_name": best_track["full_name"],
                    "email": "",
                    "is_enrolled": False,
                    "seen_frames": best_track["seen_frames"],
                    "match_score": round(max(0.0, best_score), 3),
                }
                used_ids.add(best_track["employee_id"])
            else:
                guest_id = f"PERSON-{self._next_guest_num:02d}"
                guest_name = f"Person {self._next_guest_num}"
                self._next_guest_num += 1
                new_track = {
                    "employee_id": guest_id,
                    "full_name": guest_name,
                    "embedding": emb,
                    "cx": cx,
                    "cy": cy,
                    "seen_frames": 1,
                }
                self._session_tracks.append(new_track)
                assigned[f_idx] = {
                    "employee_id": guest_id,
                    "full_name": guest_name,
                    "email": "",
                    "is_enrolled": False,
                    "seen_frames": 1,
                    "match_score": 1.0,
                }
                used_ids.add(guest_id)

        return [item for item in assigned if item is not None]
