"""Shared configuration, target COCO classes, and processing limits."""

import os
from pathlib import Path

from dotenv import load_dotenv

# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")

DEFAULT_OUTPUT_DIR = BASE_DIR / "outputs"
STORAGE_DIR = BASE_DIR / "storage"
UPLOAD_DIR = STORAGE_DIR / "uploads"
JOB_OUTPUT_DIR = STORAGE_DIR / "jobs"

# PostgreSQL configuration (local or cloud via .env)
DATABASE_URL = os.getenv(
    "DATABASE_URL",
    "postgresql://postgres:postgres@localhost:5432/object_tracking_db",
)
PG_JOBS_TABLE = os.getenv("PG_JOBS_TABLE", "jobs")
PG_ZONES_TABLE = os.getenv("PG_ZONES_TABLE", "zones")
PG_CONNECT_TIMEOUT_SEC = int(os.getenv("PG_CONNECT_TIMEOUT_SEC", "2"))

# Supported input video formats
ALLOWED_VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov"}

# CPU-friendly processing and upload limits
MAX_FRAME_WIDTH = 960
MAX_UPLOAD_SIZE_BYTES = 100 * 1024 * 1024  # 100 MB
MAX_VIDEO_DURATION_SECONDS = 120.0        # 2 minutes

# Detection & tracking defaults
DEFAULT_MODEL_NAME = "yolov8n.pt"
DEFAULT_TRACKER = "botsort.yaml"
DEFAULT_CONFIDENCE = 0.25
DEFAULT_IMGSZ = 480
TRAIL_MAX_LENGTH = 30
STATIONARY_DISPLACEMENT_THRESHOLD_PX = 3.0  # Net displacement below this -> "Stationary"
DIRECTION_WINDOW_POINTS = 10                # Recent points window for instantaneous direction

# Target COCO class IDs and names
TARGET_CLASSES = {
    0: "person",
    1: "bicycle",
    2: "car",
    3: "motorcycle",
    5: "bus",
    7: "truck",
    14: "bird",
    15: "cat",
    16: "dog",
    17: "horse",
    18: "sheep",
    19: "cow",
}

TARGET_CLASS_IDS = list(TARGET_CLASSES.keys())

# High-level category grouping for summary counts
CLASS_TO_CATEGORY = {
    "person": "humans",
    "bicycle": "vehicles",
    "car": "vehicles",
    "motorcycle": "vehicles",
    "bus": "vehicles",
    "truck": "vehicles",
    "bird": "animals",
    "cat": "animals",
    "dog": "animals",
    "horse": "animals",
    "sheep": "animals",
    "cow": "animals",
}

CATEGORIES = ("humans", "vehicles", "animals")
