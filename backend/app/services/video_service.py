"""
Video deepfake detection pipeline.

Video-only functionality:
- Analyze every decoded video frame.
- Detect every face in each frame using the existing YuNet detector.
- Reject low-quality and hand-obstructed faces.
- Classify every accepted face using the existing image classifier.
- Aggregate predictions using a unique-frame fake-evidence threshold.
- Preserve the existing API response structure and Grad-CAM output.

No changes to the image detection pipeline or face_detector.py.
"""

from __future__ import annotations

import os
import tempfile
import time
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
import torch
import torch.nn.functional as F
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

from app.core.config import settings
from app.services import model_registry
from app.services.face_detector import face_detector
from app.services.gradcam import GradCAM, overlay_heatmap
from app.utils.exceptions import CorruptedFileError, NoFaceDetectedError
from app.utils.preprocessing import bgr_to_base64_jpeg, bgr_to_tensor


# Video-only face-quality thresholds
MIN_FACE_SIZE = 64
MIN_FACE_CONFIDENCE = 0.50
MIN_SHARPNESS = 20.0
MIN_BRIGHTNESS = 20.0
MAX_BRIGHTNESS = 245.0
MAX_DARK_PIXELS = 0.90
MAX_BRIGHT_PIXELS = 0.90
MIN_FACE_INSIDE_RATIO = 0.90

MIN_LANDMARKS_IN_OBSTRUCTION_REGION = 2
MIN_REGION_OVERLAP_RATIO = 0.12

# Initial video-level threshold; calibrate using a representative test set.
FAKE_FRAME_THRESHOLD = 0.30

# A face is considered fake evidence when its fake probability reaches
# the existing image classifier's configured threshold.
HAND_MODEL_PATH = (
    Path(__file__).resolve().parents[2]
    / "weights"
    / "hand_landmarker.task"
)


def _create_hand_landmarker():
    """Initialize MediaPipe hand detection for video analysis."""
    if not HAND_MODEL_PATH.is_file():
        raise RuntimeError(
            f"MediaPipe hand model not found: {HAND_MODEL_PATH}"
        )

    options = vision.HandLandmarkerOptions(
        base_options=python.BaseOptions(
            model_asset_path=str(HAND_MODEL_PATH)
        ),
        running_mode=vision.RunningMode.IMAGE,
        num_hands=2,
        min_hand_detection_confidence=0.35,
        min_hand_presence_confidence=0.35,
        min_tracking_confidence=0.35,
    )

    return vision.HandLandmarker.create_from_options(options)


def _intersection_ratio(box_a, box_b):
    """Intersection area divided by the area of the facial region."""
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b

    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)

    intersection = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    region_area = max(1, (bx2 - bx1) * (by2 - by1))

    return intersection / region_area


def _hand_obstructs_face(frame, box, hand_landmarker):
    """Reject a face when detected hands overlap its eye or mouth regions."""
    if frame is None or frame.size == 0 or box is None:
        return True

    frame_h, frame_w = frame.shape[:2]

    x1 = max(0, int(box.x))
    y1 = max(0, int(box.y))
    x2 = min(frame_w, int(box.x + box.w))
    y2 = min(frame_h, int(box.y + box.h))

    face_w = x2 - x1
    face_h = y2 - y1

    if face_w <= 0 or face_h <= 0:
        return True

    eye_region = (
        int(x1 + 0.10 * face_w),
        int(y1 + 0.16 * face_h),
        int(x1 + 0.90 * face_w),
        int(y1 + 0.50 * face_h),
    )

    mouth_region = (
        int(x1 + 0.12 * face_w),
        int(y1 + 0.52 * face_h),
        int(x1 + 0.88 * face_w),
        int(y1 + 0.92 * face_h),
    )

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    mp_image = mp.Image(
        image_format=mp.ImageFormat.SRGB,
        data=np.ascontiguousarray(rgb),
    )

    result = hand_landmarker.detect(mp_image)

    if not result.hand_landmarks:
        return False

    for hand in result.hand_landmarks:
        points = [
            (
                int(round(point.x * frame_w)),
                int(round(point.y * frame_h)),
            )
            for point in hand
        ]

        if not points:
            continue

        hand_box = (
            min(p[0] for p in points),
            min(p[1] for p in points),
            max(p[0] for p in points) + 1,
            max(p[1] for p in points) + 1,
        )

        for region in (eye_region, mouth_region):
            landmarks_inside = sum(
                region[0] <= px <= region[2]
                and region[1] <= py <= region[3]
                for px, py in points
            )

            overlap = _intersection_ratio(hand_box, region)

            if (
                landmarks_inside >= MIN_LANDMARKS_IN_OBSTRUCTION_REGION
                or overlap >= MIN_REGION_OVERLAP_RATIO
            ):
                return True

    return False


def _face_quality(frame, box):
    """Return (usable, crop) after video-specific quality checks."""
    if frame is None or frame.size == 0 or box is None:
        return False, None

    height, width = frame.shape[:2]

    x1, y1 = int(box.x), int(box.y)
    x2, y2 = int(box.x + box.w), int(box.y + box.h)

    face_w = x2 - x1
    face_h = y2 - y1

    if face_w < MIN_FACE_SIZE or face_h < MIN_FACE_SIZE:
        return False, None

    if getattr(box, "score", 1.0) < MIN_FACE_CONFIDENCE:
        return False, None

    inside_w = max(0, min(x2, width) - max(x1, 0))
    inside_h = max(0, min(y2, height) - max(y1, 0))

    inside_ratio = (
        inside_w * inside_h
    ) / max(face_w * face_h, 1)

    if inside_ratio < MIN_FACE_INSIDE_RATIO:
        return False, None

    crop = face_detector.crop_with_margin(frame, box)

    if crop is None or crop.size == 0:
        return False, None

    if min(crop.shape[:2]) < MIN_FACE_SIZE:
        return False, None

    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)

    if cv2.Laplacian(gray, cv2.CV_64F).var() < MIN_SHARPNESS:
        return False, None

    brightness = float(np.mean(gray))
    dark_ratio = float(np.mean(gray < 25))
    bright_ratio = float(np.mean(gray > 245))

    if (
        brightness < MIN_BRIGHTNESS
        or brightness > MAX_BRIGHTNESS
        or dark_ratio > MAX_DARK_PIXELS
        or bright_ratio > MAX_BRIGHT_PIXELS
    ):
        return False, None

    return True, crop


def analyze_video(file_bytes: bytes, filename: str) -> dict:
    start = time.perf_counter()
    suffix = os.path.splitext(filename)[1] or ".mp4"

    with tempfile.NamedTemporaryFile(
        suffix=suffix,
        delete=False,
    ) as tmp:
        tmp.write(file_bytes)
        tmp_path = tmp.name

    cap = None
    hand_landmarker = None

    try:
        cap = cv2.VideoCapture(tmp_path)

        if not cap.isOpened():
            raise CorruptedFileError(
                filename,
                "the video container/codec could not be opened by OpenCV/FFmpeg",
            )

        fps = cap.get(cv2.CAP_PROP_FPS)
        if not np.isfinite(fps) or fps <= 0:
            fps = 25.0

        hand_landmarker = _create_hand_landmarker()

        # Existing image classifier. Its implementation and weights are unchanged.
        model = model_registry.image_model
        model.eval()

        timeline = []
        fake_probs = []

        frames_processed = 0
        frames_with_face = 0
        total_faces_detected = 0
        faces_rejected = 0

        # Unique-frame aggregation:
        # frame index -> probabilities of all accepted faces in that frame.
        frame_fake_probs = {}

        best_fake_prob = -1.0
        best_frame_bgr = None
        best_face_crop_resized = None

        frame_idx = 0

        # Decode and analyze every frame without frame sampling.
        while True:
            ok, frame = cap.read()

            if not ok:
                break

            frames_processed += 1
            face_boxes = face_detector.detect(frame)

            if not face_boxes:
                frame_idx += 1
                continue

            total_faces_detected += len(face_boxes)
            accepted_face_probs = []

            for face_index, face_box in enumerate(face_boxes):
                usable, region = _face_quality(frame, face_box)

                if not usable or region is None:
                    faces_rejected += 1
                    continue

                if _hand_obstructs_face(
                    frame,
                    face_box,
                    hand_landmarker,
                ):
                    faces_rejected += 1
                    continue

                input_tensor = bgr_to_tensor(region).to(settings.DEVICE)

                with torch.no_grad():
                    logits = model(input_tensor)
                    probs = (
                        F.softmax(logits, dim=1)
                        .squeeze(0)
                        .detach()
                        .cpu()
                        .numpy()
                    )

                if len(probs) < 2:
                    raise RuntimeError(
                        "The image classifier must return REAL and FAKE probabilities."
                    )

                fake_prob = float(probs[1])

                fake_probs.append(fake_prob)
                accepted_face_probs.append(fake_prob)

                timeline.append({
                    "frame_index": frame_idx,
                    "timestamp_sec": round(frame_idx / fps, 3),
                    "face_index": face_index,
                    "fake_probability": round(fake_prob, 4),
                    "face_detected": True,
                })

                if fake_prob > best_fake_prob:
                    best_fake_prob = fake_prob
                    best_frame_bgr = frame.copy()
                    best_face_crop_resized = cv2.resize(
                        region,
                        (
                            settings.IMAGE_INPUT_SIZE,
                            settings.IMAGE_INPUT_SIZE,
                        ),
                    )

            # Each frame is counted once, even when it contains several faces.
            if accepted_face_probs:
                frames_with_face += 1
                frame_fake_probs[frame_idx] = accepted_face_probs

            frame_idx += 1

        cap.release()
        cap = None

        if not frame_fake_probs:
            raise NoFaceDetectedError(
                "a clear, sufficiently large, unobstructed face "
                "in the analyzed video"
            )

        # For each usable frame, calculate the proportion of its accepted
        # faces whose fake probability crosses the image model threshold.
        frame_fake_ratios = {}

        for index, probabilities in frame_fake_probs.items():
            fake_face_count = sum(
                probability >= settings.FAKE_THRESHOLD
                for probability in probabilities
            )

            frame_fake_ratios[index] = (
                fake_face_count / len(probabilities)
            )

        # A frame is considered to show fake evidence when at least half
        # of its accepted faces are classified as fake.
        FRAME_FAKE_EVIDENCE_THRESHOLD = 0.50

        fake_frame_count = sum(
            ratio >= FRAME_FAKE_EVIDENCE_THRESHOLD
            for ratio in frame_fake_ratios.values()
        )

        usable_frame_count = len(frame_fake_ratios)
        fake_frame_ratio = fake_frame_count / usable_frame_count

        # Final video-level decision based on unique usable frames.
        label = (
            "FAKE"
            if fake_frame_ratio >= FAKE_FRAME_THRESHOLD
            else "REAL"
        )

        # Keep the existing probability fields for API compatibility.
        # The final label is determined by the frame-percentage rule.
        mean_fake_prob = float(np.mean(fake_probs))

        confidence = (
            fake_frame_ratio
            if label == "FAKE"
            else 1.0 - fake_frame_ratio
        )

        heatmap_b64 = None
        frame_b64 = None

        if best_face_crop_resized is not None:
            input_tensor = bgr_to_tensor(
                best_face_crop_resized
            ).to(settings.DEVICE)

            input_tensor.requires_grad_(True)

            cam = GradCAM(model, model.get_target_layer())

            try:
                heatmap, _ = cam(input_tensor, class_idx=1)
            finally:
                cam.close()

            overlaid = overlay_heatmap(
                best_face_crop_resized,
                heatmap,
            )

            heatmap_b64 = bgr_to_base64_jpeg(overlaid)
            frame_b64 = bgr_to_base64_jpeg(best_frame_bgr)

        elapsed_ms = (time.perf_counter() - start) * 1000

        return {
            "label": label,
            "confidence": round(float(confidence), 4),
            "fake_probability": round(mean_fake_prob, 4),
            "real_probability": round(1.0 - mean_fake_prob, 4),
            "frames_analyzed": frames_processed,
            "frames_with_face": frames_with_face,
            "processing_time_ms": round(elapsed_ms, 2),
            "timeline": timeline,
            "most_suspicious_frame_base64": frame_b64,
            "most_suspicious_heatmap_base64": heatmap_b64,
            "total_faces_detected": total_faces_detected,
            "faces_classified": len(fake_probs),
            "faces_rejected": faces_rejected,
            "usable_frames": usable_frame_count,
            "fake_frames": fake_frame_count,
            "fake_frame_ratio": round(float(fake_frame_ratio), 4),
            "fake_frame_threshold": FAKE_FRAME_THRESHOLD,
        }

    finally:
        if cap is not None:
            cap.release()

        if hand_landmarker is not None:
            hand_landmarker.close()

        try:
            os.unlink(tmp_path)
        except OSError:
            pass