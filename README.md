# AI-Based Multi-Object Detection and Movement Tracking System

Modular Computer Vision + Full-Stack Python system built with **YOLOv8n**, **BoT-SORT**, **OpenCV**, **NumPy**, **Matplotlib**, **FastAPI**, **PostgreSQL**, **ReportLab**, **imageio-ffmpeg**, **HTML/CSS/vanilla JS**, and **Chart.js**.

## Setup
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Configure PostgreSQL in `.env` (see `.env.example`):
```env
DATABASE_URL=postgresql://postgres:postgres@localhost:5432/object_tracking_db
PG_JOBS_TABLE=jobs
PG_CONNECT_TIMEOUT_SEC=2
```

## Stage 1: AI Engine (CLI)
```powershell
python main.py samples\person-bicycle-car-detection.mp4
```
Optional flags: `--output-dir outputs`, `--frame-skip 1`, `--conf 0.25`.

## Stage 2 & 3: Web App & Analytics Dashboard
```powershell
python run_web.py
```
Open `http://127.0.0.1:8000` in your browser.

### API Endpoints
- `GET /` — Web UI (Home, Upload, Results & Analytics Dashboard, History)
- `GET /api/health` — Server & PostgreSQL health check
- `POST /api/upload` — Upload and validate MP4/AVI/MOV (max 100 MB / 2 min)
- `POST /api/start/{job_id}` — Start background tracking (blocks duplicate runs)
- `GET /api/status/{job_id}` — Real-time progress % and status
- `GET /api/results/{job_id}` — Summary counts and video metadata
- `GET /api/video/{job_id}` — Range-capable H.264 stream (`?download=1` for download)
- `GET /api/history` — Recent jobs from PostgreSQL (with graceful offline fallback)
- `GET /api/analytics/{job_id}` — Full post-processing analytics from saved tracking JSON
- `GET /api/analytics/{job_id}/snapshot` — Resized clean frame snapshot
- `GET /api/analytics/{job_id}/heatmap` — Gaussian centroid heatmap overlay (`?download=1` for PNG download)
- `POST /api/analytics/{job_id}/entry-exit` — Debounced IN/OUT line-crossing calculation
- `DELETE /api/analytics/{job_id}/entry-exit` — Clear saved entry/exit counting line
- `GET /api/analytics/{job_id}/report.pdf` — Download multi-section PDF analytics report (includes zones & prediction)
- `GET /api/analysis/{job_id}/frames` — Per-frame tracking data for video overlay & click-to-seek
- `GET /api/analysis/{job_id}/prediction` — Constant-velocity Kalman trajectory prediction (0.5–5s horizon, pixels)
- `GET /api/analysis/{job_id}/zones` — List saved polygon/rectangle/line zones
- `POST /api/analysis/{job_id}/zones` — Create a zone (coordinates saved in original video resolution)
- `PUT /api/analysis/{job_id}/zones/{zone_id}` — Update an existing zone
- `DELETE /api/analysis/{job_id}/zones/{zone_id}` — Delete a zone (`DELETE /api/analysis/{job_id}/zones` clears all)
- `POST /api/analysis/{job_id}/zones/import` — Import/replace zones from JSON
- `POST /api/analysis/{job_id}/zones/compute` — Compute entry/exit, occupancy, and dwell time stats
- `GET /api/analysis/{job_id}/zones/stats` — Retrieve computed zone statistics & timeline events
