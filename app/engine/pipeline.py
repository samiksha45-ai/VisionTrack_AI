"""Main video processing pipeline: detection, BoT-SORT tracking, annotation, and JSON export."""

from __future__ import annotations

import ctypes
import gc
import json
import sys
import threading
import time
from collections import Counter, defaultdict, deque
from pathlib import Path
from typing import Any, Callable, Deque, Dict, List, Optional, Tuple

import cv2
import numpy as np

from app.config import (
    CATEGORIES,
    CLASS_TO_CATEGORY,
    DEFAULT_CONFIDENCE,
    DEFAULT_IMGSZ,
    DEFAULT_OUTPUT_DIR,
    MAX_FRAME_WIDTH,
    STATIONARY_DISPLACEMENT_THRESHOLD_PX,
    TARGET_CLASSES,
    TRAIL_MAX_LENGTH,
)
from app.engine.tracker_utils import (
    compute_displacement_and_vector,
    compute_path_length,
    compute_recent_direction,
    get_id_color,
    vector_to_compass,
)
from app.engine.video_io import (
    VideoCancelledError,
    VideoValidationError,
    reencode_to_h264,
    resize_frame_if_needed,
    validate_video_file,
)

ProgressCallback = Callable[[float, str], None]


class VideoProcessingError(Exception):
    """Raised when video validation, tracking, or encoding fails."""


class JobCancelledError(Exception):
    """Raised when processing is cancelled by the user."""


def _notify(callback: Optional[ProgressCallback], percent: float, message: str) -> None:
    """Safely invoke progress_callback if provided."""
    if callback is not None:
        callback(round(min(100.0, max(0.0, percent)), 2), message)


def _draw_object_overlay(
    frame: np.ndarray,
    bbox: List[int],
    centroid: List[int],
    track_id: int,
    class_name: str,
    confidence: float,
    trail: Deque[Tuple[int, int]],
    direction: str,
    dir_unit: Tuple[float, float],
) -> None:
    """Draw bounding box, Class #ID label, trail, and direction arrow/text onto frame."""
    color = get_id_color(track_id)
    x1, y1, x2, y2 = bbox
    cx, cy = centroid

    # 1. Trajectory trail (last ~30 points)
    if len(trail) >= 2:
        pts = np.array(trail, dtype=np.int32).reshape((-1, 1, 2))
        cv2.polylines(frame, [pts], isClosed=False, color=color, thickness=2, lineType=cv2.LINE_AA)

    # 2. Bounding box
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

    # 3. Label: Class #ID (confidence)
    label = f"{class_name} #{track_id} ({confidence:.2f})"
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.52
    thickness = 1
    (tw, th), baseline = cv2.getTextSize(label, font, font_scale, thickness)
    label_y_top = max(0, y1 - th - baseline - 6)
    label_y_bottom = label_y_top + th + baseline + 6
    cv2.rectangle(
        frame,
        (x1, label_y_top),
        (min(frame.shape[1] - 1, x1 + tw + 8), label_y_bottom),
        color,
        -1,
    )
    cv2.putText(
        frame,
        label,
        (x1 + 4, label_y_bottom - baseline - 2),
        font,
        font_scale,
        (0, 0, 0),
        thickness,
        cv2.LINE_AA,
    )

    # 4. Centroid dot + direction arrow/text
    cv2.circle(frame, (cx, cy), 4, color, -1, lineType=cv2.LINE_AA)
    if direction != "Stationary":
        arrow_len = 28
        end_x = int(round(cx + dir_unit[0] * arrow_len))
        end_y = int(round(cy + dir_unit[1] * arrow_len))
        cv2.arrowedLine(
            frame,
            (cx, cy),
            (end_x, end_y),
            color,
            2,
            tipLength=0.35,
            line_type=cv2.LINE_AA,
        )

    dir_text = f"Dir: {direction}"
    dir_y = min(frame.shape[0] - 8, y2 + 16)
    cv2.putText(
        frame,
        dir_text,
        (x1 + 2, dir_y),
        font,
        0.48,
        color,
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        frame,
        dir_text,
        (x1 + 2, dir_y),
        font,
        0.48,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )


def process_video(
    input_path: Path | str,
    output_dir: Path | str = DEFAULT_OUTPUT_DIR,
    output_prefix: Optional[str] = None,
    frame_skip: int = 1,
    conf: float = DEFAULT_CONFIDENCE,
    imgsz: int = DEFAULT_IMGSZ,
    max_width: int = MAX_FRAME_WIDTH,
    progress_callback: Optional[ProgressCallback] = None,
    cancel_event: Optional[threading.Event] = None,
) -> Dict[str, Any]:
    """Run YOLOv8n + BoT-SORT detection and tracking on a video.

    Produces:
      1. H.264 annotated MP4 video.
      2. Structured tracking JSON with video info, summaries, objects, and frame records.
    """
    if frame_skip < 1:
        raise VideoProcessingError("frame_skip must be >= 1.")

    _notify(progress_callback, 1.0, "Validating input video...")
    try:
        meta = validate_video_file(input_path, max_width=max_width)
    except VideoValidationError as exc:
        raise VideoProcessingError(str(exc)) from exc

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    prefix = output_prefix or meta.path.stem

    raw_video_path = out_dir / f"{prefix}_raw_temp.mp4"
    final_video_path = out_dir / f"{prefix}_annotated.mp4"
    json_path = out_dir / f"{prefix}_tracking.json"

    _notify(progress_callback, 4.0, "Loading YOLOv8n + BoT-SORT tracker...")
    from app.engine.detector import ObjectTracker

    tracker = ObjectTracker(conf=conf, imgsz=imgsz)

    cap = cv2.VideoCapture(str(meta.path))
    if not cap.isOpened():
        raise VideoProcessingError(f"Failed to reopen video: {meta.path}")

    out_fps = max(1.0, meta.fps / float(frame_skip))
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(
        str(raw_video_path),
        fourcc,
        out_fps,
        (meta.resized_width, meta.resized_height),
    )
    if not writer.isOpened():
        cap.release()
        raise VideoProcessingError("Failed to initialize OpenCV VideoWriter.")

    # Per-track state
    trails: Dict[int, Deque[Tuple[int, int]]] = defaultdict(
        lambda: deque(maxlen=TRAIL_MAX_LENGTH)
    )
    track_points: Dict[int, List[List[int]]] = defaultdict(list)
    track_first_frame: Dict[int, int] = {}
    track_last_frame: Dict[int, int] = {}
    track_class_votes: Dict[int, Counter] = defaultdict(Counter)
    track_conf_sum: Dict[int, Dict[str, float]] = defaultdict(lambda: defaultdict(float))
    track_confidences: Dict[int, List[float]] = defaultdict(list)
    track_step_dirs: Dict[int, Counter] = defaultdict(Counter)

    frame_records: List[Dict[str, Any]] = []
    processed_frames = 0
    frame_idx = 0
    start_time = time.perf_counter()

    try:
        while True:
            if cancel_event is not None and cancel_event.is_set():
                raise JobCancelledError("Video processing was cancelled by the user.")

            ok, frame = cap.read()
            if not ok or frame is None:
                break

            if frame_idx % frame_skip != 0:
                frame_idx += 1
                continue

            resized = resize_frame_if_needed(
                frame, (meta.resized_width, meta.resized_height)
            )
            detections = tracker.track_frame(resized)

            frame_objs: List[Dict[str, Any]] = []
            for det in detections:
                tid = det.track_id
                cx, cy = det.centroid

                trails[tid].append((cx, cy))
                track_points[tid].append([cx, cy])
                if tid not in track_first_frame:
                    track_first_frame[tid] = frame_idx
                track_last_frame[tid] = frame_idx

                track_class_votes[tid][det.class_name] += 1
                track_conf_sum[tid][det.class_name] += det.confidence
                track_confidences[tid].append(det.confidence)

                direction, dir_unit = compute_recent_direction(list(trails[tid]))
                if direction != "Stationary":
                    track_step_dirs[tid][direction] += 1

                _draw_object_overlay(
                    frame=resized,
                    bbox=det.bbox,
                    centroid=det.centroid,
                    track_id=tid,
                    class_name=det.class_name,
                    confidence=det.confidence,
                    trail=trails[tid],
                    direction=direction,
                    dir_unit=dir_unit,
                )

                frame_objs.append(
                    {
                        "track_id": tid,
                        "class_name": det.class_name,
                        "confidence": det.confidence,
                        "bbox": det.bbox,
                        "centroid": det.centroid,
                        "direction": direction,
                    }
                )

            writer.write(resized)
            frame_records.append(
                {
                    "frame_index": frame_idx,
                    "timestamp_sec": round(frame_idx / meta.fps, 3),
                    "objects": frame_objs,
                }
            )
            processed_frames += 1

            if meta.frame_count > 0 and (processed_frames % 5 == 0 or frame_idx == meta.frame_count - 1):
                pct = 5.0 + 85.0 * min(1.0, (frame_idx + 1) / float(meta.frame_count))
                _notify(
                    progress_callback,
                    pct,
                    f"Tracking objects: frame {frame_idx + 1}/{meta.frame_count}",
                )

            frame_idx += 1
    except JobCancelledError:
        if raw_video_path.exists():
            raw_video_path.unlink(missing_ok=True)
        raise
    finally:
        cap.release()
        writer.release()

    if processed_frames == 0:
        if raw_video_path.exists():
            raw_video_path.unlink(missing_ok=True)
        raise VideoProcessingError("No frames could be processed from the video.")

    # Release YOLO/PyTorch memory back to OS before spawning FFmpeg H.264 encode
    del tracker
    gc.collect()
    if sys.platform.startswith("linux"):
        try:
            ctypes.CDLL("libc.so.6").malloc_trim(0)
        except Exception:
            pass

    _notify(progress_callback, 92.0, "Re-encoding annotated video to H.264...")
    try:
        reencode_to_h264(
            raw_video_path,
            final_video_path,
            cancel_event=cancel_event,
        )
    except VideoCancelledError as exc:
        raise JobCancelledError(str(exc)) from exc
    finally:
        if raw_video_path.exists():
            raw_video_path.unlink(missing_ok=True)

    elapsed = max(1e-6, time.perf_counter() - start_time)
    processing_fps = processed_frames / elapsed

    # Build per-object summaries (assign each unique track ID to exactly one canonical class)
    _notify(progress_callback, 96.0, "Generating tracking statistics and JSON...")
    object_summaries: List[Dict[str, Any]] = []
    class_counts: Counter = Counter()
    category_counts: Dict[str, int] = {cat: 0 for cat in CATEGORIES}
    track_ids_by_class: Dict[str, List[int]] = defaultdict(list)

    for tid in sorted(track_points.keys()):
        votes = track_class_votes[tid]
        # Tie-break by cumulative confidence so every track ID belongs to one class only.
        canonical_class = max(
            votes.keys(),
            key=lambda cname: (votes[cname], track_conf_sum[tid][cname]),
        )
        category = CLASS_TO_CATEGORY.get(canonical_class, "other")
        pts = track_points[tid]
        dx, dy, net_disp_px = compute_displacement_and_vector(pts[0], pts[-1])
        path_len_px = compute_path_length(pts)

        dominant_dir = vector_to_compass(
            dx, dy, threshold_px=STATIONARY_DISPLACEMENT_THRESHOLD_PX
        )
        if (
            dominant_dir == "Stationary"
            and path_len_px >= STATIONARY_DISPLACEMENT_THRESHOLD_PX * 2.0
            and track_step_dirs[tid]
        ):
            dominant_dir = track_step_dirs[tid].most_common(1)[0][0]

        avg_conf = sum(track_confidences[tid]) / len(track_confidences[tid])

        class_counts[canonical_class] += 1
        if category in category_counts:
            category_counts[category] += 1
        track_ids_by_class[canonical_class].append(tid)

        object_summaries.append(
            {
                "track_id": tid,
                "class_name": canonical_class,
                "category": category,
                "first_frame": track_first_frame[tid],
                "last_frame": track_last_frame[tid],
                "frame_count": len(pts),
                "avg_confidence": round(avg_conf, 4),
                "displacement_px": round(net_disp_px, 2),
                "path_length_px": round(path_len_px, 2),
                "displacement_unit": "pixels",
                "dominant_direction": dominant_dir,
                "trajectory": pts,
            }
        )

    all_target_class_counts = {
        cname: int(class_counts.get(cname, 0)) for cname in TARGET_CLASSES.values()
    }
    has_detections = len(object_summaries) > 0
    summary = {
        "total_unique_objects": len(object_summaries),
        "category_counts": category_counts,
        "class_counts": all_target_class_counts,
        "detected_classes": {k: int(v) for k, v in sorted(class_counts.items())},
        "track_ids_by_class": dict(sorted(track_ids_by_class.items())),
        "has_detections": has_detections,
        "message": (
            "Tracking completed successfully."
            if has_detections
            else "No target objects (humans, vehicles, or animals) were detected in this video."
        ),
    }

    video_info = {
        "filename": meta.path.name,
        "fps": round(meta.fps, 3),
        "output_fps": round(out_fps, 3),
        "width": meta.resized_width,
        "height": meta.resized_height,
        "original_width": meta.original_width,
        "original_height": meta.original_height,
        "duration_seconds": round(meta.duration_seconds, 3),
        "frame_count": meta.frame_count,
        "processed_frames": processed_frames,
        "frame_skip": frame_skip,
        "processing_time_seconds": round(elapsed, 3),
        "processing_fps": round(processing_fps, 2),
    }

    payload = {
        "video_info": video_info,
        "summary": summary,
        "objects": object_summaries,
        "frames": frame_records,
    }

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, separators=(",", ":"))

    _notify(progress_callback, 100.0, "Processing complete.")

    return {
        "annotated_video_path": str(final_video_path),
        "tracking_json_path": str(json_path),
        "video_info": video_info,
        "summary": summary,
    }
