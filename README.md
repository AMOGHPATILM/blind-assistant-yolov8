# Real-Time Blind Assistant (YOLOv8 + Metric Depth + Interruptible TTS)

Real-time obstacle detection and spoken guidance for blind users, optimized for a **4 GB VRAM laptop GPU (RTX 2050)**.

## Models Included
- **`models/best.pt`** *(auto-selected by default)* — Fine-tuned on Open Images V7 (**34 indoor + outdoor classes**: `person`, `dog`, `cat`, `car`, `bus`, `truck`, `motorcycle`, `bicycle`, `van`, `wheelchair`, `traffic light`, `traffic sign`, `stop sign`, `street light`, `fire hydrant`, `bench`, `waste container`, `tree`, `stairs`, `door`, `door handle`, `window`, `building`, `chair`, `table`, `couch`, `bed`, `bottle`, `laptop`, `mobile phone`, `backpack`, `umbrella`, `handbag`, `book`).
- **`models/yolov8n.pt`** — Original pretrained **80-class COCO** model (has extra indoor/kitchen/desk objects like `tv`, `mouse`, `keyboard`, `cup`, `remote`, `sink`, `toilet`).
- **Metric Depth** — **Depth Anything V2 Metric Small** (`indoor` and `outdoor`), cached locally in Hugging Face cache and loaded offline-first.

## Key Features
- **Threaded Camera Capture (`LatestFrameReader`)**: Background reader drops stale DroidCam/HTTP buffered frames and auto-reconnects.
- **Smart Auto-Defaults**: Picks `models/best.pt` (`imgsz=640, conf=0.35`) if present, or `models/yolov8n.pt` (`imgsz=512, conf=0.45`).
- **Metric Distance Estimation (`scripts/depth_estimator.py`)**: FP16 depth every Nth frame with inner-box lower-median sampling, EMA smoothing, and offline-first cache loading.
- **Noise Filtering & Plural Counts**: Filters far objects (`--max-announce-dist`, auto `5m` indoor / `10m` outdoor) and passive background labels (`building`, `window`, `street light` unless `<= 2m`, `tree` unless `<= 3.5m`), and says natural counts (`"2 people 1.4 meters ahead"`).
- **Approaching-Object Warnings (`ApproachTracker`)**: Tracks closing speed per `(zone, class)` and warns `"car approaching, 4.2 meters ahead"` with zero extra VRAM.
- **Interruptible TTS + Proximity Beep**: Single warm PowerShell `System.Speech` process using `SpeakAsync` + `SpeakAsyncCancelAll()` so urgent `< 1.5m` warnings interrupt immediately, plus a 100 ms beep (`--beep-dist 1.0`).
- **Headless Mode (`--no-gui`)** and **Optional Async Ollama LLM (`--llm`)**.

## Quick Start

### 1. Live DroidCam (uses `models/best.pt` automatically)
```powershell
# Indoor mode
python scripts/assist_live.py --source http://<PHONE_IP>:4747/video --env indoor

# Outdoor mode
python scripts/assist_live.py --source http://<PHONE_IP>:4747/video --env outdoor

# Audio-only headless mode (lowest CPU overhead)
python scripts/assist_live.py --source http://<PHONE_IP>:4747/video --env outdoor --no-gui
```

### 2. Local Webcam or Original 80-Class COCO Model
```powershell
# Webcam with models/best.pt
python scripts/assist_live.py --source 0 --env indoor

# Switch back to 80-class COCO model
python scripts/assist_live.py --source 0 --model models/yolov8n.pt --env indoor
```

### 3. Optional Async Ollama LLM / Offline Benchmark
```powershell
# Async Ollama LLM (keep Ollama running locally)
python scripts/assist_live.py --source 0 --llm --llm-model phi3

# Single-image dry-run benchmark
python scripts/assist_live.py --image datasets/images/test_image.jpg --dry-run
```

## Live Controls
- `q` — Quit cleanly *(or `Ctrl+C` in `--no-gui` mode)*
- `m` — Toggle side-by-side metric depth colormap preview
- `s` — Mute / unmute speech and beep

## Retraining with More Outdoor Hazards
Use [notebooks/02_train_outdoor_colab.ipynb](notebooks/02_train_outdoor_colab.ipynb) on a free Colab T4 GPU. It includes an optional **Roboflow Universe merge cell** for ground-level hazards (`pothole`, `curb`, `crosswalk`, `bollard`, `manhole`, `ramp`) and tips for scaling up to `MAX_TRAIN_SAMPLES = 12000` with `BASE_MODEL = 'yolov8s.pt'`.
