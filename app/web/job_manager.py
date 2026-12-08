"""Background job orchestration, duplicate-run protection, and progress tracking."""

from __future__ import annotations

import threading
import uuid
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Tuple

from app.config import DEFAULT_CONFIDENCE, JOB_OUTPUT_DIR
from app.db.postgres import JobRepository, utc_now_iso
from app.engine.pipeline import VideoProcessingError, process_video
from app.engine.video_io import VideoMetadata


class DuplicateProcessingError(Exception):
    """Raised when attempting to start an already-active or completed job."""


class JobNotFoundError(Exception):
    """Raised when a requested job_id does not exist."""


class JobManager:
    """Coordinates background video analysis jobs with duplicate-run blocking."""

    def __init__(
        self,
        repository: Optional[JobRepository] = None,
        processor_fn: Callable[..., Dict[str, Any]] = process_video,
    ) -> None:
        self.repo = repository or JobRepository()
        self.processor_fn = processor_fn
        self._lock = threading.Lock()
        self._active_job_id: Optional[str] = None
        self._live_progress: Dict[str, Tuple[float, str]] = {}

    def create_uploaded_job(
        self, meta: VideoMetadata, original_filename: str, job_id: Optional[str] = None
    ) -> Tuple[Dict[str, Any], Optional[str]]:
        """Persist metadata for a newly uploaded & validated video."""
        jid = job_id or uuid.uuid4().hex[:12]
        doc: Dict[str, Any] = {
            "job_id": jid,
            "filename": original_filename,
            "file_size_bytes": meta.file_size_bytes,
            "duration_seconds": round(meta.duration_seconds, 3),
            "fps": round(meta.fps, 3),
            "frame_count": meta.frame_count,
            "width": meta.resized_width,
            "height": meta.resized_height,
            "original_width": meta.original_width,
            "original_height": meta.original_height,
            "status": "uploaded",
            "progress": 0.0,
            "progress_message": "Ready to start analysis.",
            "error": None,
            "video_info": None,
            "summary": None,
            "file_paths": {
                "input_video": str(meta.path),
                "annotated_video": None,
                "tracking_json": None,
            },
            "started_at": None,
            "completed_at": None,
        }
        return self.repo.create_job(doc)

    def start_job(
        self,
        job_id: str,
        frame_skip: int = 1,
        conf: float = DEFAULT_CONFIDENCE,
    ) -> Tuple[Dict[str, Any], Optional[str]]:
        """Start background processing for job_id, blocking duplicate runs."""
        with self._lock:
            job, db_err = self.repo.get_job(job_id)
            if job is None:
                raise JobNotFoundError(f"Job '{job_id}' was not found.")

            status = job.get("status")
            if status in {"queued", "processing"}:
                raise DuplicateProcessingError(
                    f"Job '{job_id}' is already {status}."
                )
            if status == "completed":
                raise DuplicateProcessingError(
                    f"Job '{job_id}' has already been processed."
                )
            if self._active_job_id is not None and self._active_job_id != job_id:
                raise DuplicateProcessingError(
                    f"Another job ('{self._active_job_id}') is currently processing. "
                    "Please wait for it to finish."
                )

            input_path = (job.get("file_paths") or {}).get("input_video")
            if not input_path or not Path(input_path).exists():
                raise VideoProcessingError("Uploaded source video is missing on disk.")

            self._active_job_id = job_id
            self._live_progress[job_id] = (0.0, "Queued for processing...")
            updated, db_err = self.repo.update_job(
                job_id,
                {
                    "status": "queued",
                    "progress": 0.0,
                    "progress_message": "Queued for processing...",
                    "error": None,
                    "frame_skip": frame_skip,
                    "conf": conf,
                    "started_at": utc_now_iso(),
                    "completed_at": None,
                },
            )

        worker = threading.Thread(
            target=self._run_worker,
            args=(job_id, Path(input_path), frame_skip, conf),
            daemon=True,
        )
        worker.start()
        return updated or job, db_err

    def _run_worker(
        self, job_id: str, input_path: Path, frame_skip: int, conf: float
    ) -> None:
        """Background worker that executes the Stage 1 engine and persists status."""
        last_persisted_pct = -5.0
        self.repo.update_job(
            job_id,
            {
                "status": "processing",
                "progress": 1.0,
                "progress_message": "Initializing object detection and tracking...",
            },
        )
        with self._lock:
            self._live_progress[job_id] = (1.0, "Initializing object detection and tracking...")

        def on_progress(pct: float, msg: str) -> None:
            nonlocal last_persisted_pct
            with self._lock:
                self._live_progress[job_id] = (pct, msg)
            if pct - last_persisted_pct >= 5.0 or pct >= 90.0:
                last_persisted_pct = pct
                self.repo.update_job(
                    job_id,
                    {
                        "status": "processing",
                        "progress": pct,
                        "progress_message": msg,
                    },
                )

        job_out_dir = JOB_OUTPUT_DIR / job_id
        try:
            result = self.processor_fn(
                input_path=input_path,
                output_dir=job_out_dir,
                output_prefix=job_id,
                frame_skip=frame_skip,
                conf=conf,
                progress_callback=on_progress,
            )
            self.repo.update_job(
                job_id,
                {
                    "status": "completed",
                    "progress": 100.0,
                    "progress_message": "Analysis complete.",
                    "error": None,
                    "video_info": result["video_info"],
                    "summary": result["summary"],
                    "file_paths": {
                        "input_video": str(input_path),
                        "annotated_video": result["annotated_video_path"],
                        "tracking_json": result["tracking_json_path"],
                    },
                    "completed_at": utc_now_iso(),
                },
            )
            with self._lock:
                self._live_progress[job_id] = (100.0, "Analysis complete.")
        except Exception as exc:
            err_msg = str(exc) or exc.__class__.__name__
            self.repo.update_job(
                job_id,
                {
                    "status": "failed",
                    "progress_message": "Analysis failed.",
                    "error": err_msg,
                    "completed_at": utc_now_iso(),
                },
            )
        finally:
            with self._lock:
                if self._active_job_id == job_id:
                    self._active_job_id = None

    def get_status(self, job_id: str) -> Tuple[Dict[str, Any], Optional[str]]:
        """Return live status and progress percentage for job_id."""
        job, db_err = self.repo.get_job(job_id)
        if job is None:
            raise JobNotFoundError(f"Job '{job_id}' was not found.")

        with self._lock:
            live = self._live_progress.get(job_id)
        progress = job.get("progress", 0.0)
        message = job.get("progress_message", "")
        if live is not None and job.get("status") in {"queued", "processing"}:
            progress, message = live

        return (
            {
                "job_id": job_id,
                "filename": job.get("filename"),
                "status": job.get("status"),
                "progress": progress,
                "progress_message": message,
                "error": job.get("error"),
                "updated_at": job.get("updated_at"),
            },
            db_err,
        )

    def get_results(self, job_id: str) -> Tuple[Dict[str, Any], Optional[str]]:
        """Return full job summary and file references for a completed job."""
        job, db_err = self.repo.get_job(job_id)
        if job is None:
            raise JobNotFoundError(f"Job '{job_id}' was not found.")
        return job, db_err
