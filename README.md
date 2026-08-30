# Argus

Real-time surveillance camera pipeline with face detection, embedding, watchlist matching, object tracking, behaviour analytics (loitering, footfall, occupancy), structured logging, and notification alerting. Wraps YuNet (face detection), YOLOv8n (object detection), and ArcFace (face embeddings) into a single-threaded, instrumented pipeline exposed via a FastAPI layer with a live monitoring dashboard.

**Version 1.1.0** | 209 tests passing

---

## Architecture

```
┌─────────────────────────────────────────────────────────────────────┐
│                        FastAPI  (api.py)                             │
│   GET /           Dashboard (live feed + stats + logs)               │
│   GET /health     Liveness probe                                     │
│   GET /stats      Pipeline performance summary (JSON)                │
│   GET /logs       Tail recent detection events (JSONL)               │
│   POST /detect    Upload image → detections (JSON)                   │
│   POST /verify-face  Upload image + label → enroll face              │
│   WS /ws/stream   Annotated JPEG frames @ 5 FPS                     │
│   GET /cameras    List managed cameras                               │
│   POST /cameras   Add camera                                         │
│   DELETE /cameras/{id}  Remove camera                                │
│   GET /alerts     Recent alert events                                │
│   GET /behaviour, POST /behaviour/config,/defaults,/reset            │
│   GET /notifications, POST /notifications/read,(/read-all)           │
├─────────────────────────────────────────────────────────────────────┤
│                    CameraManager  (camera_manager.py)                │
│   ┌──────────┐    ┌──────────┐    ┌──────────┐                     │
│   │ Camera 0 │    │ Camera 1 │    │ Camera N │   ← daemon threads   │
│   └────┬─────┘    └────┬─────┘    └────┬─────┘                     │
├────────┼───────────────┼────────────────┼───────────────────────────┤
│   ┌────▼──────┐   ┌────▼──────┐   ┌────▼──────┐                    │
│   │  Frame    │   │  Frame    │   │  Frame    │                     │
│   │ Acquisition│  │ Acquisition│  │ Acquisition│  (RTSP/file/cam)   │
│   └────┬──────┘   └────┬──────┘   └────┬──────┘                    │
│   ┌────▼───────────────▼───────────────▼──────┐                    │
│   │           DetectionPipeline                │                    │
│   │                                            │                    │
│   │  ┌─────────────┐  ┌──────────────────┐    │                    │
│   │  │ FaceDetector │  │ ObjectDetector   │    │                    │
│   │  │ (YuNet/ONNX)│  │ (YOLOv8n/Ultraly)│   │                    │
│   │  └──────┬──────┘  └────────┬─────────┘    │                    │
│   │         │                  │               │                    │
│   │  ┌──────▼──────┐          │               │                    │
│   │  │ FaceEmbedder│          │               │                    │
│   │  │ (ArcFace)   │          │               │                    │
│   │  └──────┬──────┘          │               │                    │
│   │  ┌──────▼──────┐          │               │                    │
│   │  │  Watchlist   │          │               │                    │
│   │  │ (.npz/.json)│          │               │                    │
│   │  └─────────────┘          │               │                    │
│   │                                            │                    │
│   │  PipelineStats    DetectionLogger          │                    │
│   │  (p50/p95/p99)    (JSONL/CSV)             │                    │
│   └────────────────────────────────────────────┘                    │
│                │                                                      │
│   ┌────────────▼────────────┐       ┌───────────────────────────┐     │
│   │       SORTTracker       │       │   BehaviourAnalytics      │     │
│   │   (tracker.py)          │──────▶│   loitering, dwell,       │     │
│   │   stable IDs per target │       │   footfall, occupancy     │     │
│   └─────────────────────────┘       └────────────┬──────────────┘     │
├─────────────────────────────────────────────────────────────────────┤
│                    AlertManager  (alerts.py)                         │
│   AlertRule triggers:                                               │
│     MATCHED    — face matches watchlist (similarity >= threshold)    │
│     UNMATCHED  — face detected, no watchlist hit (unknown person)    │
│     IN_ZONE    — detection bbox centre inside a defined Zone         │
│   Actions: console log / webhook POST / file append                  │
│   Cooldown debounce suppresses alert storms                          │
├─────────────────────────────────────────────────────────────────────┤
│                     NotificationStore  (notifications.py)            │
│   Alerts + behaviour events → dashboard bell icon (GET /notifications)│
└─────────────────────────────────────────────────────────────────────┘
```

---

## D-SPARTA Stages Validated

This pipeline implements and validates the following D-SPARTA (Distributed Smart Platform for Automated Real-time Threat Analysis) stages end-to-end:

| Stage | Module | What It Does | Validated |
|---|---|---|---|
| **Frame Acquisition** | `frame_acquisition.py` | Captures frames from webcam, RTSP, or video file. Threaded reader with EOF handling, staleness detection, frame dropping. | ✅ |
| **Pre-processing** | `detection_pipeline.py` | Resize, colour conversion, padding for face crops (20% pad ratio in `face_embedding.py`). | ✅ |
| **Feature Extraction — Face Detection** | `face_detection.py` | YuNet ONNX model detects face bounding boxes with confidence scores. | ✅ |
| **Feature Extraction — Object Detection** | `object_detection.py` | YOLOv8n detects persons, animals, and objects with COCO class mapping. | ✅ |
| **Feature Extraction — Face Embedding** | `face_embedding.py` | ArcFace (MobileFaceNet, 512-D) extracts L2-normalised face embeddings via ONNX Runtime. | ✅ |
| **Template Generation** | `watchlist.py` | Embeddings enrolled as `.npz` files with `index.json`. Cosine similarity matching with configurable threshold. | ✅ |
| **Alert / Notification** | `alerts.py`, `notifications.py` | Rule-based alerting: matched faces, unmatched faces, zone intrusion. Wired into an in-memory `NotificationStore` that powers the dashboard bell. | ✅ |
| **Tracking & Behaviour** | `tracker.py`, `behaviour.py` | SORT-style IoU tracking with stable IDs; loitering/dwell analytics, line-crossing footfall and occupancy estimates. | ✅ |
| **Logging / Persistence** | `detection_logger.py` | Structured JSONL and CSV logging of every detection event (bbox, confidence, embedding, match). | ✅ |
| **Performance Monitoring** | `pipeline_stats.py` | Rolling-window latency tracking (mean/p50/p95/p99) per stage, FPS, skip rate. | ✅ |

**Stages NOT implemented** (future work): distributed messaging (Kafka/MQTT), cloud ingestion, dashboard aggregation across nodes.

---

## Quick Start

### Local (no Docker)

```bash
# Clone and set up
git clone <repo-url> && cd Argus
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Run tests (209 tests)
pytest tests/ -v
```

### Launch the Dashboard (Recommended)

The dashboard is the easiest way to see everything working — live video feed, face detection, object detection, and real-time stats in your browser.

```bash
# Activate the virtual environment first
source .venv/bin/activate

# Start with a sample video (no camera needed)
python serve.py --source test_traffic.mp4

# Or use your own video
python serve.py --source /path/to/your/video.mp4

# Or use your webcam
python serve.py --source 0
```

Then open **http://localhost:8000** in your browser.

**Optional flags:**
```bash
python serve.py \
  --source test_traffic.mp4 \
  --target-fps 2 \
  --watchlist-dir watchlist/ \
  --log-file logs/detections.jsonl \
  --loiter-zone 160,150,480,430 \
  --cross-line 320,0,320,576 \
  --port 8000
```

### Alternative: CLI Live Window (requires display)

```bash
# OpenCV window with live detections
python -m argus.detection_pipeline --source 0
```

### Docker

```bash
# Build and start
docker compose up --build

# API + dashboard at http://localhost:8000
# Models download on first run (~30 MB)
```

### Docker Compose Profiles

| Profile | Service | Description |
|---|---|---|
| *(default)* | `argus` | API server + dashboard (headless, no display needed) |
| `dev` | `argus-dev` | Live OpenCV window (requires X11: `xhost +local:docker`) |

---

## Dashboard Testing Guide

Once the server is running, open **http://localhost:8000** and try each tab:

### Tab 1: LIVE (Real-Time Feed)
- Shows the video stream with **bounding boxes** drawn around every detected face and object
- The sidebar displays live stats: FPS, frame count, and per-stage latency (how fast each AI model runs)
- Labels appear on each detection: `person`, `car`, `dog`, `face`, etc.

### Tab 2: DETECT (Snap & Detect)
- Upload any **photo or image** from your computer
- Argus runs face detection + object detection on it and returns results as JSON
- Good for testing: upload a group photo and see how many faces/objects it finds

### Tab 3: ENROLL FACE (Watchlist)
- Upload a **clear photo of a person's face** + type their name
- Argus saves the face as an embedding in the watchlist
- After enrolling, go back to the LIVE tab — if that person appears in the video, their name shows up in the detection results
- **Try it:** enroll yourself, then point your webcam at your face

### Tab 4: LOGS (Detection History)
- Shows a chronological list of every detection event
- Each entry includes: timestamp, bounding box coordinates, confidence score, label, and match status
- Useful for reviewing what the system detected over time

### Tab 5: HEALTH (Performance)
- Detailed pipeline performance breakdown
- Shows mean, p50, p95, p99 latency for each stage (face detect, object detect, embed, match)
- Displays uptime, FPS, and frame skip rate

### Tab 6: BEHAVIOUR (Tracking + Loitering + Footfall)
- **SORT tracking** keeps a stable ID on every face/object, so the same person is a single track
- **Loitering** fires when a track dwells inside a configured zone longer than the dwell threshold
- **Footfall/occupancy** counts tracks crossing a configured line (in vs out) and estimates current occupancy
- Buttons: **Load Default Zones/Line** (central dwell zone + mid-frame door line), **Reset Counters**
- The bell icon (top-right) collects every alert — watchlist matches, zone alerts, loitering and crossing events — with mark-as-read support

### What to Test

| Test | How |
|---|---|
| **Tracking** | Play the traffic video → each car/person keeps a stable `#track_id` as it moves |
| **Loitering** | Load defaults, leave a person in the central zone → a loitering notification appears in the bell |
| **Footfall** | Watch occupancy rise/fall as tracks cross the mid-frame door line |
| **Notifications** | Bell icon turns red with unread count; open it, view details, mark read |
| **Object detection** | Play the traffic video → cars, people, bags get bounding boxes |
| **Face detection** | Point webcam at a face → blue bounding box with confidence score |
| **Face enrollment** | Go to ENROLL FACE tab → upload photo + name → return to LIVE tab |
| **Watchlist matching** | Enroll a face, then show it on camera → name appears in detection |
| **Snap & detect** | Go to DETECT tab → upload any image → see all detections as JSON |
| **Performance stats** | Watch the HEALTH tab → see real-time latency per AI model |
| **Detection logs** | Go to LOGS tab → review every detection event with timestamps |

---

## CLI Reference

### Dashboard Server (recommended)

```
python serve.py [OPTIONS]

Options:
  --source SOURCE          Webcam index, RTSP URL, or video file path [default: 0]
  --target-fps FLOAT       Target frame rate (skips frames if behind)
  --imgsz INT              Detection input size [default: 320]
  --conf FLOAT             Confidence threshold [default: 0.25]
  --max-object-fps FLOAT   Rate-limit object detector
  --watchlist-dir DIR      Directory of enrolled face embeddings
  --log-file PATH          Structured detection log (JSONL or CSV)
  --perf-log PATH          Per-frame performance log (JSONL)
  --match-threshold FLOAT  Cosine similarity threshold [default: 0.4]
  --no-tracking            Disable SORT tracking + behaviour analytics
  --loiter-zone X1,Y1,X2,Y2  Pixel bbox to watch for loitering
  --cross-line X1,Y1,X2,Y2  Pixel endpoints of a footfall line
  --dwell-threshold FLOAT  Seconds inside a zone before loitering fires [default: 5.0]
  --host HOST              API server host [default: 0.0.0.0]
  --port PORT              API server port [default: 8000]
```

### Pipeline CLI (direct control)

```
python -m argus.detection_pipeline [OPTIONS]

Options:
  --source SOURCE          Webcam index, RTSP URL, or video file path [default: 0]
  --target-fps FLOAT       Target frame rate (skips frames if behind)
  --imgsz INT              Detection input size [default: 320]
  --conf FLOAT             Confidence threshold [default: 0.25]
  --animal-only            Only detect animals (no objects)
  --no-person              Exclude person detections
  --max-object-fps FLOAT   Rate-limit object detector
  --duration FLOAT         Stop after N seconds
  --watchlist-dir DIR      Directory of enrolled face embeddings
  --log-file PATH          Structured detection log (JSONL or CSV)
  --perf-log PATH          Per-frame performance log (JSONL)
  --match-threshold FLOAT  Cosine similarity threshold [default: 0.4]
  --api                    Launch FastAPI server instead of live window
  --host HOST              API server host [default: 0.0.0.0]
  --port PORT              API server port [default: 8000]
```

---

## API Reference

All endpoints accept/return JSON. The dashboard is served at `GET /`.

### `GET /health`
```json
{"status": "ok", "version": "1.0.0"}
```

### `GET /stats`
```json
{
  "fps": 0.93,
  "frames_total": 2011,
  "frames_skipped": 0,
  "skip_rate_pct": 0.0,
  "stages": {
    "detect.yunet": {"mean_ms": 83.0, "p50_ms": 86.0, "p95_ms": 97.6, "calls": 10},
    "detect.yolov8n": {"mean_ms": 1928.6, "p50_ms": 1062.3, "p95_ms": 10392.0, "calls": 10},
    "total": {"mean_ms": 2011.7, "p50_ms": 1149.1, "p95_ms": 10481.8, "calls": 10}
  }
}
```

### `POST /detect`
Upload a JPEG/PNG image, get detections back:
```bash
curl -X POST http://localhost:8000/detect -F "file=@image.jpg"
```
```json
{
  "detections": [
    {"bbox": [120.0, 45.0, 280.0, 210.0], "confidence": 0.87, "label": "person", "kind": "object", "source": "yolov8n"},
    {"bbox": [150.0, 60.0, 220.0, 160.0], "confidence": 0.92, "label": "face", "kind": "face", "source": "yunet", "match_label": "Alice", "match_similarity": 0.85}
  ]
}
```

### `POST /verify-face`
Enroll a face into the watchlist:
```bash
curl -X POST http://localhost:8000/verify-face \
  -F "file=@photo.jpg" \
  -F "label=Alice"
```
```json
{"enrolled": true, "label": "Alice", "embedding_dim": 512, "similarity_to_existing": null}
```

### `GET /logs?limit=20`
```json
[
  {
    "timestamp": 1700000000.0,
    "frame_index": 42,
    "detections": [
      {"kind": "face", "label": "face", "confidence": 0.92, "bbox": [150, 60, 220, 160], "source": "yunet", "match_label": "Alice", "match_similarity": 0.85}
    ]
  }
]
```

### `WebSocket /ws/stream`
Connects and receives JSON messages at ~5 FPS:
```json
{
  "image": "<base64-encoded JPEG>",
  "detections": [...],
  "fps": 0.9,
  "behaviour": {
    "tracks": 4,
    "occupancy": 2,
    "footfall_in": 5,
    "footfall_out": 3,
    "active_loiterers": 1,
    "events": [...]
  }
}
```
Note: the image is annotated with track IDs and, when analytics are on, the
loitering zones and crossing lines are drawn on top.

### `GET /behaviour`
Live behaviour summary: configured zones/lines, footfall by line, active
loiterers and recent events.
```json
{
  "enabled": true,
  "dwell_threshold_s": 5.0,
  "active_loiterers": 1,
  "total_footfall_in": 5,
  "total_footfall_out": 3,
  "zones": [{"name": "lobby", "bbox": [0.25, 0.25, 0.75, 0.75]}],
  "lines": [{"name": "door", "p1": [0.5, 0.05], "p2": [0.5, 0.95], "inside_side": -1}],
  "footfall": {"door": {"in": 5, "out": 3, "occupancy": 2}},
  "recent_events": []
}
```

### `POST /behaviour/config`
Set dwell zones and crossing lines (pixel coords unless `"normalized": true`):
```bash
curl -X POST http://localhost:8000/behaviour/config \
  -H "Content-Type: application/json" \
  -d '{"normalized": true,
       "dwell_threshold_s": 5.0,
       "zones": [{"name": "lobby", "bbox": [0.25, 0.25, 0.75, 0.75]}],
       "lines": [{"name": "door", "p1": [0.5, 0.05], "p2": [0.5, 0.95], "inside_side": -1}]}'
```

### `POST /behaviour/defaults`
Preload a central dwell zone + mid-frame crossing line (demo helper).

### `POST /behaviour/reset`
Reset counters, tracks and zone/line crossing state.

### `GET /notifications?limit=30`
Dashboard notification centre (watchlist alerts, zone alerts, loitering, crossings):
```json
{
  "items": [{"id": "1788052643907-3", "ts": 1788052643.9, "kind": "behaviour",
             "title": "Loitering · lobby", "message": "track #7 (person) in 'lobby' for 12s",
             "severity": "medium", "unread": true}],
  "unread": 2
}
```

### `POST /notifications/read`
Mark specific notifications as read:
```bash
curl -X POST http://localhost:8000/notifications/read \
  -H "Content-Type: application/json" \
  -d '{"ids": ["1788052643907-3"]}'
```

### `POST /notifications/read-all`
Mark all notifications as read.

---

## Module Reference

| Module | Key Classes | Purpose |
|---|---|---|
| `frame_acquisition.py` | `FrameAcquisition` | Threaded frame reader (webcam, RTSP, file) |
| `face_detection.py` | `FaceDetector` | YuNet face detection |
| `object_detection.py` | `ObjectDetector` | YOLOv8n object/animal detection |
| `face_embedding.py` | `FaceEmbedder` | ArcFace 512-D face embeddings |
| `watchlist.py` | `Watchlist`, `FaceMatch` | Persistent face identity store |
| `detection.py` | `Detection`, `Detector` | Core data types and ABC |
| `detection_pipeline.py` | `DetectionPipeline` | Orchestrates detectors + embedding + matching |
| `detection_logger.py` | `DetectionLogger`, `DetectionRecord` | Structured JSONL/CSV logging |
| `pipeline_stats.py` | `PipelineStats`, `PerfLogger`, `StageStats` | Rolling-window latency analytics |
| `alerts.py` | `AlertManager`, `AlertRule`, `Zone` | Rule-based alerting with cooldown |
| `tracker.py` | `SORTTracker`, `Track` | IoU-based multi-object tracking with stable IDs |
| `behaviour.py` | `BehaviourAnalytics`, `CrossingLine`, `BehaviourEvent` | Loitering, dwell, line-crossing footfall, occupancy |
| `notifications.py` | `NotificationStore` | In-memory notification centre for the dashboard bell |
| `camera_manager.py` | `CameraManager`, `CameraConfig` | Multi-camera orchestration |
| `api.py` | `app` (FastAPI) | REST API + WebSocket live stream |
| `dashboard.py` | `dashboard_html()` | Self-contained HTML monitoring UI |

---

## Performance

Measured on CPU (no GPU) with `test_traffic.mp4` (768x576, 10 FPS):

| Stage | Mean Latency | Notes |
|---|---|---|
| Face detection (YuNet) | ~95 ms | Runs every frame |
| Object detection (YOLOv8n) | ~13700 ms | Rate-limited to 5 FPS |
| Face embedding (ArcFace) | <1 ms | Only when faces detected |
| Watchlist matching | <1 ms | Cosine similarity |
| **End-to-end** | **~13800 ms** | Bottleneck: YOLOv8n on CPU |

With `--target-fps 1` and `--max-object-fps 1`, the pipeline maintains 1 FPS with sub-second face detection latency.

---

## Project Structure

```
Argus/
├── serve.py                   # Dashboard launcher (recommended entry point)
├── argus/
│   ├── __init__.py              # Package exports, version 1.0.0
│   ├── detection.py             # Detection dataclass, Detector ABC, draw_detections
│   ├── face_detection.py        # FaceDetector (YuNet ONNX)
│   ├── object_detection.py      # ObjectDetector (YOLOv8n)
│   ├── face_embedding.py        # FaceEmbedder (ArcFace ONNX, 512-D)
│   ├── watchlist.py             # Watchlist (.npz persistence, cosine matching)
│   ├── detection_pipeline.py    # DetectionPipeline orchestrator + CLI
│   ├── detection_logger.py      # DetectionLogger (JSONL/CSV)
│   ├── frame_acquisition.py     # FrameAcquisition (threaded reader)
│   ├── pipeline_stats.py        # PipelineStats, PerfLogger, StageStats
│   ├── alerts.py                # AlertManager, AlertRule, Zone
│   ├── camera_manager.py        # CameraManager (multi-camera threads)
│   ├── api.py                   # FastAPI app
│   ├── dashboard.py             # HTML dashboard
│   └── models.py                # Model download/cache helpers
├── tests/
│   ├── test_detection.py        # 11 tests
│   ├── test_embedding_watchlist.py  # 40 tests
│   ├── test_frame_acquisition.py    # 19 tests
│   ├── test_perf_stats.py       # 19 tests
│   ├── test_api.py              # 22 tests
│   ├── test_alerts.py           # 39 tests
│   ├── test_camera_manager.py   # 8 tests
│   └── data/                    # Hermetic test fixtures (zidane.jpg, models)
├── scripts/                     # Utility scripts (dataset builder, demo video)
├── data/classes/                # 81 COCO class folders with sample images
├── wheelhouse/                  # Pre-built wheels for offline install
├── Dockerfile                   # Multi-stage CPU build
├── docker-compose.yml           # Production + dev profiles
├── requirements.txt             # Pinned dependencies
├── demo.mp4                     # Short demo clip (3s)
├── test_traffic.mp4             # Sample traffic video (79s, cars + people)
├── test_people.mp4              # Sample people video (2.8MB)
└── test_street.mp4              # Sample street video (1.6MB)
```

---

## Sample Output

### Live HUD Overlay
```
pipeline  0.9 fps  acq  0.3ms  total 2011.7ms
yunet    83.0ms  yolov8n 1928.6ms  embed   0.0ms  skip  0.0%
face:2  animal:0  object:1  matched:1
```

### Console Alert
```
WARNING:argus.alerts:ALERT [unknown_face] face detected face (confidence=0.87, match=? 0.00)
WARNING:argus.alerts:ALERT [lobby_intrusion] object person (confidence=0.72, match=? 0.00)
```

### Performance JSONL (`--perf-log stats.jsonl`)
```json
{"ts": 1700000000.0, "frame_index": 0, "fps": 0.5, "stages": {"detect.yunet": 0.083, "detect.yolov8n": 1.929, "total": 2.012}}
```

### Detection JSONL (`--log-file detections.jsonl`)
```json
{"timestamp": 1700000000.0, "frame_index": 0, "detections": [{"kind": "face", "label": "face", "confidence": 0.92, "bbox": [150.0, 60.0, 220.0, 160.0], "source": "yunet", "match_label": "Alice", "match_similarity": 0.85}]}
```

---

## Environment Variables

| Variable | Default | Description |
|---|---|---|
| `ARGUS_SOURCE` | `0` | Camera source (index, RTSP URL, or file path) |
| `ARGUS_MODEL_DIR` | `~/.cache/argus/models` | Model weights cache directory |
| `ARGUS_WATCHLIST_DIR` | `~/.cache/argus/watchlist` | Watchlist persistence directory |
| `ARGUS_LOG_DIR` | `./logs` | Detection log output directory |
| `ARGUS_PORT` | `8000` | API server port (docker-compose only) |

---

## License

Internal project — not yet licensed for redistribution.


i need it to test something from fog snow , dust, underwater, air, and so on