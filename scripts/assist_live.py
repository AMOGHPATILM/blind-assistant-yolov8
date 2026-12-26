"""Real-Time Blind Assistant using YOLOv8 (FP16), Metric Depth, Approaching Alerts, and Interruptible TTS."""

import argparse
import os
import re
import subprocess
import sys
import threading
import time
from collections import defaultdict, deque
from typing import Dict, List, Optional, Set, Tuple

import cv2
import numpy as np
import torch
from ultralytics import YOLO

try:
    import winsound
except Exception:
    winsound = None

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if THIS_DIR not in sys.path:
    sys.path.insert(0, THIS_DIR)

from depth_estimator import (
    DepthEstimator,
    DistanceSmoother,
    colorize_depth,
    estimate_box_distance,
)

# Optional LLM (Ollama) summarizer
try:
    import ollama
except Exception:
    ollama = None

DEFAULT_BEST_MODEL_PATH = os.path.normpath(os.path.join(THIS_DIR, "..", "models", "best.pt"))
DEFAULT_BASE_MODEL_PATH = os.path.normpath(os.path.join(THIS_DIR, "..", "models", "yolov8n.pt"))
DEFAULT_STREAM_URL = os.getenv("CAMERA_URL", "http://10.204.210.244:4747/video")
ZONE_SPLIT = (0.33, 0.66)
ZONE_PHRASES = {
    "center": "ahead",
    "left": "on your left",
    "right": "on your right",
}
MAX_UTTERANCE_LEN = 16

# Background classes that cause audio clutter unless very close
PASSIVE_CLASSES = {"building", "window", "street light"}
PASSIVE_CLOSE_DIST = 2.0
TREE_ANNOUNCE_DIST = 3.5

IRREGULAR_PLURALS = {
    "person": "people",
    "bus": "buses",
    "bench": "benches",
    "couch": "couches",
    "toothbrush": "toothbrushes",
    "knife": "knives",
    "mouse": "mice",
}


# --------------------------
# Helpers
# --------------------------
def parse_camera_source(raw_source: str):
    raw_source = str(raw_source).strip()
    if raw_source.isdigit():
        return int(raw_source)
    return raw_source


def pluralize(label: str, count: int) -> str:
    if count <= 1:
        return label
    if label in IRREGULAR_PLURALS:
        return IRREGULAR_PLURALS[label]
    if label.endswith(("s", "x", "z", "ch", "sh")):
        return f"{label}es"
    return f"{label}s"


def resolve_defaults(args) -> None:
    """Apply smart defaults tailored to models/best.pt vs models/yolov8n.pt."""
    if args.model is None:
        args.model = DEFAULT_BEST_MODEL_PATH if os.path.isfile(DEFAULT_BEST_MODEL_PATH) else DEFAULT_BASE_MODEL_PATH
    is_best = os.path.basename(args.model).lower() == "best.pt"
    if args.imgsz is None:
        args.imgsz = 640 if is_best else 512
    if args.conf is None:
        args.conf = 0.35 if is_best else 0.45
    if args.max_announce_dist is None:
        args.max_announce_dist = 10.0 if args.env == "outdoor" else 5.0


def trigger_beep(freq: int = 1200, duration_ms: int = 100) -> None:
    """Play a short non-blocking proximity beep on Windows."""
    if winsound is None:
        return

    def _play():
        try:
            winsound.Beep(int(freq), int(duration_ms))
        except Exception:
            pass

    threading.Thread(target=_play, daemon=True).start()


# --------------------------
# Camera reader (latest frame only — eliminates HTTP buffer lag)
# --------------------------
class LatestFrameReader:
    """Continuously grabs frames in a daemon thread so the main loop never reads stale buffered frames."""

    def __init__(self, source, reconnect_delay: float = 1.5):
        self.source = source
        self.reconnect_delay = reconnect_delay
        self._cap = None
        self._lock = threading.Lock()
        self._frame: Optional[np.ndarray] = None
        self._frame_id = 0
        self._stop = threading.Event()
        self._connected = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _open_capture(self) -> Optional[cv2.VideoCapture]:
        cap = cv2.VideoCapture(self.source)
        if cap.isOpened():
            try:
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            except Exception:
                pass
            return cap
        cap.release()
        return None

    def start(self, wait_timeout: float = 5.0) -> bool:
        self._cap = self._open_capture()
        if self._cap is None:
            return False
        self._connected.set()
        self._thread.start()
        return self._connected.wait(timeout=wait_timeout)

    def _run(self):
        while not self._stop.is_set():
            if self._cap is None or not self._cap.isOpened():
                self._connected.clear()
                if self._stop.wait(self.reconnect_delay):
                    break
                self._cap = self._open_capture()
                if self._cap is not None:
                    self._connected.set()
                continue

            ret, frame = self._cap.read()
            if not ret or frame is None:
                self._connected.clear()
                try:
                    self._cap.release()
                except Exception:
                    pass
                self._cap = None
                continue

            with self._lock:
                self._frame = frame
                self._frame_id += 1
            self._connected.set()

    def get_latest(self, last_id: int, timeout: float = 0.05) -> Tuple[int, Optional[np.ndarray]]:
        deadline = time.perf_counter() + timeout
        while not self._stop.is_set():
            with self._lock:
                if self._frame is not None and self._frame_id != last_id:
                    return self._frame_id, self._frame
            if time.perf_counter() >= deadline:
                break
            time.sleep(0.002)
        return last_id, None

    def stop(self):
        self._stop.set()
        self._thread.join(timeout=2.0)
        if self._cap is not None:
            try:
                self._cap.release()
            except Exception:
                pass
            self._cap = None


# --------------------------
# Low-latency, interruptible Windows TTS via a single persistent PowerShell process
# --------------------------
def _sanitize_tts_text(text: str) -> str:
    cleaned = re.sub(r"[\r\n\t]+", " ", str(text))
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned.replace("'", "''")


class PersistentSpeechWorker:
    """
    Keeps one PowerShell System.Speech process warm using SpeakAsync so:
    - Startup cold-start penalty (~2s) is paid only once.
    - Urgent alerts immediately interrupt in-flight speech via SpeakAsyncCancelAll().
    - Normal alerts use a single-slot latest-only buffer so stale warnings are dropped.
    """

    def __init__(self, rate: int = 0, volume: int = 100, enabled: bool = True):
        self.rate = int(rate)
        self.volume = int(volume)
        self.enabled = bool(enabled)
        self._io_lock = threading.Lock()
        self._cond = threading.Condition()
        self._pending: Optional[str] = None
        self._stop = False
        self._proc: Optional[subprocess.Popen] = None
        self._thread: Optional[threading.Thread] = None

        if self.enabled:
            if self._start_process():
                self._thread = threading.Thread(target=self._run, daemon=True)
                self._thread.start()
            else:
                self.stop()

    def _start_process(self) -> bool:
        try:
            self._proc = subprocess.Popen(
                ["powershell", "-NoProfile", "-NoLogo", "-Command", "-"],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
            )
            init_cmd = (
                "Add-Type -AssemblyName System.Speech; "
                "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
                f"try {{ $s.Rate = {self.rate}; $s.Volume = {self.volume}; }} catch {{ }}; "
                "$st = try { [string]$s.State } catch { '' }; "
                "[Console]::Out.WriteLine('__READY__:' + $st); [Console]::Out.Flush()\n"
            )
            assert self._proc.stdin is not None and self._proc.stdout is not None
            self._proc.stdin.write(init_cmd)
            self._proc.stdin.flush()
            while True:
                line = self._proc.stdout.readline()
                if not line:
                    return False
                if "__READY__:" in line:
                    state = line.split("__READY__:", 1)[1].strip()
                    if not state:
                        print("[TTS WARN] Audio synthesizer reported no active voice engine (check audio device).")
                        self.enabled = False
                        return False
                    return True
        except Exception as e:
            print(f"[TTS WARN] Persistent PowerShell TTS unavailable: {e}")
            self._proc = None
            return False

    def _send_cmd(self, ps_cmd: str) -> str:
        with self._io_lock:
            if self._proc is None or self._proc.poll() is not None:
                if not self._start_process():
                    return ""
            assert self._proc is not None and self._proc.stdin is not None and self._proc.stdout is not None
            self._proc.stdin.write(
                f"{ps_cmd}; [Console]::Out.WriteLine('__END__'); [Console]::Out.Flush()\n"
            )
            self._proc.stdin.flush()
            lines = []
            while True:
                line = self._proc.stdout.readline()
                if not line or "__END__" in line:
                    break
                lines.append(line.strip())
            return "\n".join(lines)

    def _is_ready(self) -> bool:
        out = self._send_cmd("[Console]::Out.WriteLine($s.State)")
        return "Ready" in out

    def say(self, text: str, urgent: bool = False) -> None:
        if not self.enabled or not text:
            return
        safe = _sanitize_tts_text(text)
        if not safe:
            return
        if urgent:
            # Drop any pending normal alert and interrupt currently playing speech immediately
            with self._cond:
                self._pending = None
            try:
                self._send_cmd(f"$s.SpeakAsyncCancelAll(); [void]$s.SpeakAsync('{safe}')")
            except Exception as e:
                print(f"[TTS ERROR] {e}")
            return

        with self._cond:
            self._pending = safe
            self._cond.notify()

    def _run(self) -> None:
        while True:
            with self._cond:
                while self._pending is None and not self._stop:
                    self._cond.wait()
                if self._stop:
                    break
                text = self._pending
            if not text:
                continue
            try:
                if self._is_ready():
                    with self._cond:
                        # Re-read latest text in case a newer message replaced it
                        text = self._pending
                        self._pending = None
                    if text:
                        self._send_cmd(f"[void]$s.SpeakAsync('{text}')")
                else:
                    time.sleep(0.08)
            except Exception as e:
                print(f"[TTS ERROR] {e}")
                time.sleep(0.1)

    def stop(self) -> None:
        with self._cond:
            self._stop = True
            self._pending = None
            self._cond.notify_all()
        if self._thread is not None:
            self._thread.join(timeout=1.5)
        if self._proc is not None:
            try:
                with self._io_lock:
                    if self._proc.stdin is not None:
                        self._proc.stdin.write("$s.SpeakAsyncCancelAll(); exit\n")
                        self._proc.stdin.flush()
                self._proc.wait(timeout=1.5)
            except Exception:
                try:
                    self._proc.kill()
                except Exception:
                    pass
            self._proc = None


# --------------------------
# Spatial helpers, filtering, approach tracking & summarization
# --------------------------
def zone_of_bbox(xyxy, width: int, split: Tuple[float, float] = ZONE_SPLIT) -> str:
    """Return 'left'/'center'/'right' based on bounding box horizontal center."""
    x1, _, x2, _ = map(float, xyxy)
    cx = (x1 + x2) * 0.5
    f1, f2 = split
    if cx < f1 * width:
        return "left"
    if cx < f2 * width:
        return "center"
    return "right"


def filter_detections_for_speech(
    detections_by_zone: Dict[str, List[Tuple[str, Optional[float]]]],
    max_dist: float,
    include_passive: bool = False,
) -> Dict[str, List[Tuple[str, Optional[float]]]]:
    """Drop distant or passive background objects (building/window/street light) so audio stays useful."""
    filtered: Dict[str, List[Tuple[str, Optional[float]]]] = {"left": [], "center": [], "right": []}
    for z, items in detections_by_zone.items():
        for label, dist in items:
            if dist is not None and dist > max_dist:
                continue
            if not include_passive:
                if label in PASSIVE_CLASSES and (dist is None or dist > PASSIVE_CLOSE_DIST):
                    continue
                if label == "tree" and dist is not None and dist > TREE_ANNOUNCE_DIST:
                    continue
            filtered[z].append((label, dist))
    return filtered


class ApproachTracker:
    """Lightweight closing-speed estimator per (zone, label) with zero extra GPU overhead."""

    def __init__(
        self,
        speed_threshold: float = 0.7,
        min_drop_m: float = 0.4,
        min_dt_sec: float = 0.25,
        max_valid_dist: float = 8.0,
        max_plausible_speed: float = 15.0,
        ttl_sec: float = 2.0,
    ):
        self.speed_threshold = float(speed_threshold)
        self.min_drop_m = float(min_drop_m)
        self.min_dt_sec = float(min_dt_sec)
        self.max_valid_dist = float(max_valid_dist)
        self.max_plausible_speed = float(max_plausible_speed)
        self.ttl_sec = float(ttl_sec)
        self._history: Dict[Tuple[str, str], deque] = {}

    def update(
        self,
        detections_by_zone: Dict[str, List[Tuple[str, Optional[float]]]],
        now: float,
    ) -> Set[Tuple[str, str]]:
        approaching: Set[Tuple[str, str]] = set()
        # Keep closest reading per (zone, label) per frame
        frame_min: Dict[Tuple[str, str], float] = {}
        for z, items in detections_by_zone.items():
            for label, dist in items:
                if dist is None:
                    continue
                key = (z, label)
                if key not in frame_min or dist < frame_min[key]:
                    frame_min[key] = dist

        for key, dist in frame_min.items():
            hist = self._history.get(key)
            if hist is None:
                hist = deque(maxlen=6)
                self._history[key] = hist
            elif now - hist[-1][0] > self.ttl_sec:
                hist.clear()
            hist.append((now, dist))

            if len(hist) >= 2:
                t0, d0 = hist[0]
                t1, d1 = hist[-1]
                dt = t1 - t0
                drop = d0 - d1
                if dt >= self.min_dt_sec and drop >= self.min_drop_m and d1 <= self.max_valid_dist:
                    speed = drop / dt
                    if self.speed_threshold <= speed <= self.max_plausible_speed:
                        approaching.add(key)

        # Prune stale keys
        stale = [k for k, h in self._history.items() if not h or (now - h[-1][0]) > self.ttl_sec]
        for k in stale:
            del self._history[k]

        return approaching


def summarize_rule_based(
    detections_by_zone: Dict[str, List[Tuple[str, Optional[float]]]],
    urgent: bool = False,
    approaching: Optional[Set[Tuple[str, str]]] = None,
    max_items: int = 2,
) -> str:
    """Generate concise, blind-friendly guidance with plural counts, distances, and approach warnings."""
    approaching = approaching or set()
    parts: List[str] = []

    for z in ("center", "left", "right"):
        items = detections_by_zone.get(z, [])
        if not items:
            continue

        # Aggregate counts and closest distance per class inside this zone
        by_class: Dict[str, Tuple[int, Optional[float]]] = {}
        for label, dist in items:
            cnt, prev_d = by_class.get(label, (0, None))
            if dist is not None and (prev_d is None or dist < prev_d):
                best_d = dist
            else:
                best_d = prev_d
            by_class[label] = (cnt + 1, best_d)

        # Sort approaching objects first, then closest distance
        ranked = sorted(
            by_class.items(),
            key=lambda kv: (
                0 if (z, kv[0]) in approaching else 1,
                kv[1][1] if kv[1][1] is not None else 999.0,
            ),
        )
        top_label, (count, best_dist) = ranked[0]
        noun = pluralize(top_label, count)
        name_txt = f"{count} {noun}" if count > 1 else noun
        where = ZONE_PHRASES[z]
        is_app = (z, top_label) in approaching

        if is_app and best_dist is not None:
            parts.append(f"{name_txt} approaching, {best_dist:.1f} meters {where}")
        elif is_app:
            parts.append(f"{name_txt} approaching {where}")
        elif best_dist is not None:
            parts.append(f"{name_txt} {best_dist:.1f} meters {where}")
        else:
            parts.append(f"{name_txt} {where}")

        if len(parts) >= max_items:
            break

    if not parts:
        return ""

    text = ". ".join(parts)
    if urgent:
        return f"Watch out, {text}"
    return text


def evaluate_announcement(
    detections_by_zone: Dict[str, List[Tuple[str, Optional[float]]]],
    now: float,
    last_said_time: float,
    last_urgent_time: float,
    last_class_time: Dict[str, float],
    last_class_dist: Dict[str, Optional[float]],
    global_cooldown: float,
    class_cooldown: float,
    urgent_dist: float,
    urgent_cooldown: float,
    dist_delta: float,
    approaching: Optional[Set[Tuple[str, str]]] = None,
) -> Tuple[bool, bool, Dict[str, Optional[float]]]:
    """
    Decide whether to announce the current scene.
    Returns (should_speak, is_urgent, closest_dist_per_class).
    """
    approaching = approaching or set()
    closest_per_class: Dict[str, Optional[float]] = {}
    urgent_hit = False

    for z, items in detections_by_zone.items():
        for label, dist in items:
            prev = closest_per_class.get(label)
            if dist is not None and (prev is None or dist < prev):
                closest_per_class[label] = dist
            elif label not in closest_per_class:
                closest_per_class[label] = None

            if z == "center" and dist is not None and dist <= urgent_dist:
                urgent_hit = True
            if (z, label) in approaching and (z == "center" or (dist is not None and dist <= 4.0)):
                urgent_hit = True

    if not closest_per_class:
        return False, False, {}

    if urgent_hit and (now - last_urgent_time) >= urgent_cooldown:
        return True, True, closest_per_class

    if (now - last_said_time) < global_cooldown:
        return False, False, closest_per_class

    has_meaningful_update = False
    for label, dist in closest_per_class.items():
        elapsed = now - last_class_time[label]
        if elapsed >= class_cooldown:
            has_meaningful_update = True
            break
        prev_dist = last_class_dist.get(label)
        if dist is not None and prev_dist is not None and (prev_dist - dist) >= dist_delta:
            has_meaningful_update = True
            break

    return has_meaningful_update, False, closest_per_class


class AsyncSummarizer:
    """Runs optional Ollama chat summarization on a background thread so video never stalls."""

    def __init__(self, model_name: str = "phi3", enabled: bool = False):
        self.model_name = model_name
        self.enabled = bool(enabled and ollama is not None)
        if enabled and ollama is None:
            print("[WARN] ollama package not installed; using rule-based summaries.")

        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._request: Optional[Tuple[dict, list, set]] = None
        self._result: Optional[str] = None
        self._busy = False
        self._stop = False
        self._thread: Optional[threading.Thread] = None

        if self.enabled:
            self._thread = threading.Thread(target=self._run, daemon=True)
            self._thread.start()

    def request(
        self,
        detections_by_zone: Dict[str, List[Tuple[str, Optional[float]]]],
        history: List[str],
        approaching: Optional[Set[Tuple[str, str]]] = None,
    ) -> bool:
        if not self.enabled:
            return False
        with self._cond:
            if self._busy:
                return False
            snap = {k: list(v) for k, v in detections_by_zone.items()}
            self._request = (snap, list(history), set(approaching or ()))
            self._cond.notify()
            return True

    def pop_result(self) -> Optional[str]:
        with self._lock:
            res = self._result
            self._result = None
            return res

    def _call_ollama(self, detections_by_zone: dict, history: List[str], approaching: set) -> Optional[str]:
        def fmt_zone(z: str) -> str:
            items = sorted(
                detections_by_zone.get(z, []),
                key=lambda it: it[1] if it[1] is not None else 999.0,
            )
            if not items:
                return f"{z}: none"
            formatted = []
            for lbl, d in items[:4]:
                tag = f"{lbl} approaching" if (z, lbl) in approaching else lbl
                formatted.append(f"{tag} ({d:.1f}m)" if d is not None else tag)
            return f"{z}: {', '.join(formatted)}"

        context = "\n".join([fmt_zone("center"), fmt_zone("left"), fmt_zone("right")])
        recent = "; ".join(history[-3:]) if history else "none"

        prompt = (
            "You are a real-time mobility assistant for a blind user. "
            "Given detected objects and distances in meters, reply with ONE short spoken sentence "
            "(max 12 words). Mention the closest center or approaching obstacle first with exact distance. "
            "Avoid repeating recent output.\n\n"
            f"Detections:\n{context}\n\n"
            f"Recently said: {recent}\n\n"
            "Output only the sentence."
        )
        try:
            resp = ollama.chat(
                model=self.model_name,
                messages=[{"role": "user", "content": prompt}],
                options={"temperature": 0.1, "num_predict": 24},
                keep_alive="10m",
            )
            text = resp["message"]["content"].strip().strip('"')
            words = text.split()
            if len(words) > MAX_UTTERANCE_LEN:
                text = " ".join(words[:MAX_UTTERANCE_LEN])
            return text or None
        except Exception as e:
            print(f"[LLM WARN] {e}; falling back to rule-based summary.")
            return summarize_rule_based(detections_by_zone, approaching=approaching)

    def _run(self) -> None:
        while True:
            with self._cond:
                while self._request is None and not self._stop:
                    self._cond.wait()
                if self._stop:
                    break
                req = self._request
                self._request = None
                self._busy = True
            try:
                assert req is not None
                out = self._call_ollama(req[0], req[1], req[2])
                if out:
                    with self._lock:
                        self._result = out
            finally:
                with self._lock:
                    self._busy = False

    def stop(self) -> None:
        with self._cond:
            self._stop = True
            self._cond.notify_all()
        if self._thread is not None:
            self._thread.join(timeout=2.0)


# --------------------------
# Drawing / HUD
# --------------------------
def draw_overlay(
    frame: np.ndarray,
    detections: List[Tuple[Tuple[int, int, int, int], str, str, float, Optional[float]]],
    urgent_dist: float,
    approaching: Set[Tuple[str, str]],
    fps: float,
    yolo_ms: float,
    depth_ms: float,
    depth_enabled: bool,
    llm_enabled: bool,
    env: str,
    muted: bool,
) -> np.ndarray:
    canvas = frame.copy()
    h, w = canvas.shape[:2]

    x_left = int(ZONE_SPLIT[0] * w)
    x_right = int(ZONE_SPLIT[1] * w)
    cv2.line(canvas, (x_left, 0), (x_left, h), (180, 180, 180), 1)
    cv2.line(canvas, (x_right, 0), (x_right, h), (180, 180, 180), 1)

    for (x1, y1, x2, y2), label, zone, conf, dist in detections:
        is_app = (zone, label) in approaching
        if is_app or (zone == "center" and dist is not None and dist <= urgent_dist):
            color = (0, 0, 255)      # Red: urgent / approaching
        elif dist is not None and dist <= 2.5:
            color = (0, 165, 255)    # Orange: nearby
        else:
            color = (0, 220, 0)      # Green: clear/far

        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)
        tag = f"{label} {dist:.1f}m" if dist is not None else f"{label} {conf:.2f}"
        if is_app:
            tag = f"! {tag}"
        cv2.putText(
            canvas,
            tag,
            (x1, max(18, y1 - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            color,
            2,
            cv2.LINE_AA,
        )

    depth_txt = f"Depth:{depth_ms:.0f}ms({env})" if depth_enabled else "Depth:off"
    mode_txt = "LLM" if llm_enabled else "Rule"
    mute_txt = " [MUTED]" if muted else ""
    hud = f"FPS:{fps:.1f} | YOLO:{yolo_ms:.0f}ms | {depth_txt} | {mode_txt}{mute_txt}"
    cv2.rectangle(canvas, (0, 0), (w, 28), (20, 20, 20), -1)
    cv2.putText(canvas, hud, (8, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 1, cv2.LINE_AA)
    return canvas


# --------------------------
# Detection step (shared by live loop & offline benchmark)
# --------------------------
def run_frame_analysis(
    frame: np.ndarray,
    model: YOLO,
    imgsz: int,
    device,
    use_half: bool,
    conf_thres: float,
    depth_map: Optional[np.ndarray],
    smoother: DistanceSmoother,
    now: float,
):
    h, w = frame.shape[:2]
    t0 = time.perf_counter()
    results = model.predict(
        frame,
        imgsz=imgsz,
        device=device,
        conf=conf_thres,
        half=use_half,
        verbose=False,
    )
    yolo_ms = (time.perf_counter() - t0) * 1000.0

    names = results[0].names
    boxes = results[0].boxes
    detections_by_zone: Dict[str, List[Tuple[str, Optional[float]]]] = {
        "left": [],
        "center": [],
        "right": [],
    }
    raw_detections: List[Tuple[Tuple[int, int, int, int], str, str, float, Optional[float]]] = []

    if boxes is not None and len(boxes) > 0:
        for b in boxes:
            cls_id = int(b.cls)
            label = names.get(cls_id, str(cls_id))
            conf = float(b.conf)
            xyxy = b.xyxy[0].tolist()
            zone = zone_of_bbox(xyxy, w)
            dist = estimate_box_distance(depth_map, xyxy) if depth_map is not None else None
            dist = smoother.update((zone, label), dist, now=now)
            detections_by_zone[zone].append((label, dist))
            x1, y1, x2, y2 = map(int, xyxy)
            raw_detections.append(((x1, y1, x2, y2), label, zone, conf, dist))

    smoother.prune(now)
    return detections_by_zone, raw_detections, yolo_ms


# --------------------------
# CLI & Main
# --------------------------
def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Real-Time Blind Assistant (YOLOv8 + Metric Depth + Fast Interruptible TTS)")
    p.add_argument("--source", default=DEFAULT_STREAM_URL, help="DroidCam URL, video path, or webcam index (e.g. 0)")
    p.add_argument("--model", default=None, help="Path to YOLO .pt weights (auto: models/best.pt if present, else yolov8n.pt)")
    p.add_argument("--imgsz", type=int, default=None, help="YOLO input size (auto: 640 for best.pt, 512 for yolov8n.pt)")
    p.add_argument("--conf", type=float, default=None, help="YOLO confidence threshold (auto: 0.35 for best.pt, 0.45 for yolov8n.pt)")
    p.add_argument("--device", default="0" if torch.cuda.is_available() else "cpu", help="CUDA device index or 'cpu'")
    p.add_argument("--no-half", action="store_true", help="Disable FP16 half precision on CUDA")
    p.add_argument("--no-depth", action="store_true", help="Disable Depth Anything V2 Metric Small")
    p.add_argument("--env", choices=("indoor", "outdoor"), default="indoor", help="Metric depth preset")
    p.add_argument("--depth-every", type=int, default=4, help="Run depth estimation every N frames")
    p.add_argument("--max-announce-dist", type=float, default=None, help="Ignore speech for objects farther than this (auto: 5m indoor, 10m outdoor)")
    p.add_argument("--include-passive", action="store_true", help="Announce distant background classes (building/window/street light)")
    p.add_argument("--approach-speed", type=float, default=0.7, help="Closing speed (m/s) that triggers approaching-object alert")
    p.add_argument("--beep-dist", type=float, default=1.0, help="Center obstacle distance (m) for instant warning beep (0 to disable)")
    p.add_argument("--llm", action="store_true", help="Enable async Ollama LLM summarization")
    p.add_argument("--llm-model", default="phi3", help="Ollama model name when --llm is enabled")
    p.add_argument("--global-cooldown", type=float, default=3.5, help="Minimum seconds between normal summaries")
    p.add_argument("--class-cooldown", type=float, default=5.0, help="Seconds before repeating the same object class")
    p.add_argument("--urgent-dist", type=float, default=1.5, help="Center obstacle urgency threshold in meters")
    p.add_argument("--urgent-cooldown", type=float, default=1.5, help="Minimum seconds between urgent warnings")
    p.add_argument("--dist-delta", type=float, default=0.5, help="Re-announce if object moved closer by this many meters")
    p.add_argument("--no-tts", action="store_true", help="Disable spoken audio and warning beep")
    p.add_argument("--no-gui", action="store_true", help="Run headless (audio-only, no OpenCV window)")
    p.add_argument("--image", default=None, help="Run offline on a single image path instead of live camera")
    p.add_argument("--dry-run", action="store_true", help="With --image, print detections/timings/VRAM and exit")
    return p


def main() -> None:
    args = build_arg_parser().parse_args()
    resolve_defaults(args)

    device = "cpu" if str(args.device).lower() == "cpu" or not torch.cuda.is_available() else int(args.device) if str(args.device).isdigit() else args.device
    use_half = (device != "cpu") and (not args.no_half)
    depth_every = max(1, int(args.depth_every))

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    print(
        f"[INIT] YOLO: {args.model} (device={device}, imgsz={args.imgsz}, conf={args.conf}, "
        f"half={use_half}, env={args.env}, max_dist={args.max_announce_dist}m)"
    )
    model = YOLO(args.model)

    dummy = np.zeros((args.imgsz, args.imgsz, 3), dtype=np.uint8)
    model.predict(dummy, imgsz=args.imgsz, device=device, conf=args.conf, half=use_half, verbose=False)

    depth_est: Optional[DepthEstimator] = None
    if not args.no_depth:
        try:
            print(f"[INIT] Loading Depth Anything V2 Metric Small ({args.env}, half={use_half})...")
            depth_est = DepthEstimator(env=args.env, device=str(device), half=use_half)
        except Exception as e:
            print(f"[WARN] Could not load metric depth model ({e}). Continuing without distance.")
            depth_est = None

    smoother = DistanceSmoother()
    approach_tracker = ApproachTracker(speed_threshold=args.approach_speed)

    # Offline single-image mode
    if args.image:
        frame = cv2.imread(args.image)
        if frame is None:
            print(f"[ERROR] Failed to read image: {args.image}")
            sys.exit(1)

        _ = run_frame_analysis(
            frame, model, args.imgsz, device, use_half, args.conf, None, DistanceSmoother(), time.time()
        )
        depth_map = depth_est.estimate(frame) if depth_est is not None else None
        depth_ms = depth_est.last_latency_ms if depth_est is not None else 0.0
        if depth_est is not None:
            depth_map = depth_est.estimate(frame)
            depth_ms = depth_est.last_latency_ms

        det_by_zone, raw_dets, yolo_ms = run_frame_analysis(
            frame, model, args.imgsz, device, use_half, args.conf, depth_map, smoother, time.time()
        )
        speak_dets = filter_detections_for_speech(
            det_by_zone, max_dist=args.max_announce_dist, include_passive=args.include_passive
        )
        msg = summarize_rule_based(speak_dets)
        print(f"[BENCH] YOLO: {yolo_ms:.1f} ms | Depth: {depth_ms:.1f} ms")
        if torch.cuda.is_available():
            peak_mb = torch.cuda.max_memory_allocated() / (1024 * 1024)
            print(f"[BENCH] Peak CUDA VRAM allocated: {peak_mb:.1f} MB")
        print("[DETECTIONS]")
        for _, label, zone, conf, dist in raw_dets:
            dist_str = f"{dist:.2f}m" if dist is not None else "n/a"
            print(f"  - {label:16s} zone={zone:6s} conf={conf:.2f} dist={dist_str}")
        print(f"[SPEAK] {msg or '(nothing relevant within range)'}")

        if not args.dry_run and not args.no_gui:
            annotated = draw_overlay(
                frame, raw_dets, args.urgent_dist, set(), 0.0, yolo_ms, depth_ms,
                depth_est is not None, args.llm, args.env, args.no_tts
            )
            if depth_map is not None:
                annotated = np.hstack([annotated, colorize_depth(depth_map)])
            cv2.imshow("Blind Assist - Offline Test", annotated)
            cv2.waitKey(0)
            cv2.destroyAllWindows()
        return

    # Live camera mode
    source = parse_camera_source(args.source)
    print(f"[INIT] Opening camera source: {source}")
    reader = LatestFrameReader(source)
    if not reader.start(wait_timeout=5.0):
        print(f"[ERROR] Cannot open camera source: {source}")
        print("Tip: update --source http://<PHONE_IP>:4747/video or use --source 0 for webcam.")
        return

    speaker = PersistentSpeechWorker(rate=0, volume=100, enabled=(not args.no_tts))
    summarizer = AsyncSummarizer(model_name=args.llm_model, enabled=args.llm)

    last_frame_id = -1
    frame_count = 0
    cached_depth: Optional[np.ndarray] = None
    last_said_time = 0.0
    last_urgent_time = 0.0
    last_beep_time = 0.0
    last_class_time: Dict[str, float] = defaultdict(lambda: 0.0)
    last_class_dist: Dict[str, Optional[float]] = {}
    recent_phrases: deque = deque(maxlen=5)
    fps = 0.0
    prev_ts = time.perf_counter()
    show_depth_map = False
    muted = bool(args.no_tts)

    if args.no_gui:
        print("[READY] Headless mode (audio-only). Press Ctrl+C to quit.")
    else:
        print("[READY] Controls: 'q' quit | 'm' toggle depth map | 's' mute/unmute")

    try:
        while True:
            frame_id, frame = reader.get_latest(last_frame_id, timeout=0.05)
            if frame is None:
                if not args.no_gui and (cv2.waitKey(1) & 0xFF == ord("q")):
                    break
                continue
            last_frame_id = frame_id
            frame_count += 1
            now = time.time()

            dt = time.perf_counter() - prev_ts
            prev_ts = time.perf_counter()
            if dt > 0:
                inst_fps = 1.0 / dt
                fps = inst_fps if fps == 0.0 else (0.2 * inst_fps + 0.8 * fps)

            if depth_est is not None and not depth_est.disabled and (frame_count % depth_every == 1 or cached_depth is None):
                new_depth = depth_est.estimate(frame)
                if new_depth is not None:
                    cached_depth = new_depth

            det_by_zone, raw_dets, yolo_ms = run_frame_analysis(
                frame, model, args.imgsz, device, use_half, args.conf, cached_depth, smoother, now
            )

            speak_dets = filter_detections_for_speech(
                det_by_zone, max_dist=args.max_announce_dist, include_passive=args.include_passive
            )
            approaching = approach_tracker.update(speak_dets, now)

            # Instant beep when an obstacle is dangerously close ahead
            if (not muted) and args.beep_dist > 0 and (now - last_beep_time) >= 1.0:
                center_close = any(
                    (d is not None and d <= args.beep_dist) for _, d in speak_dets.get("center", [])
                )
                if center_close:
                    trigger_beep(freq=1200, duration_ms=100)
                    last_beep_time = now

            # Deliver any completed background LLM summary
            llm_text = summarizer.pop_result()
            if llm_text and not muted:
                if len(recent_phrases) == 0 or llm_text != recent_phrases[-1]:
                    print(f"[SAY-LLM] {llm_text}")
                    speaker.say(llm_text, urgent=False)
                    recent_phrases.append(llm_text)

            should_speak, is_urgent, closest_per_class = evaluate_announcement(
                speak_dets,
                now=now,
                last_said_time=last_said_time,
                last_urgent_time=last_urgent_time,
                last_class_time=last_class_time,
                last_class_dist=last_class_dist,
                global_cooldown=args.global_cooldown,
                class_cooldown=args.class_cooldown,
                urgent_dist=args.urgent_dist,
                urgent_cooldown=args.urgent_cooldown,
                dist_delta=args.dist_delta,
                approaching=approaching,
            )

            if should_speak and not muted:
                if is_urgent or not summarizer.enabled:
                    phrase = summarize_rule_based(speak_dets, urgent=is_urgent, approaching=approaching)
                    if phrase and (is_urgent or len(recent_phrases) == 0 or phrase != recent_phrases[-1]):
                        tag = "[URGENT]" if is_urgent else "[SAY]"
                        print(f"{tag} {phrase}")
                        speaker.say(phrase, urgent=is_urgent)
                        recent_phrases.append(phrase)
                        last_said_time = now
                        if is_urgent:
                            last_urgent_time = now
                        for cls, dist in closest_per_class.items():
                            last_class_time[cls] = now
                            last_class_dist[cls] = dist
                else:
                    if summarizer.request(speak_dets, list(recent_phrases), approaching=approaching):
                        last_said_time = now
                        for cls, dist in closest_per_class.items():
                            last_class_time[cls] = now
                            last_class_dist[cls] = dist

            if not args.no_gui:
                depth_ms = depth_est.last_latency_ms if depth_est is not None else 0.0
                annotated = draw_overlay(
                    frame, raw_dets, args.urgent_dist, approaching, fps, yolo_ms, depth_ms,
                    (depth_est is not None and not depth_est.disabled),
                    summarizer.enabled, args.env, muted,
                )
                if show_depth_map and cached_depth is not None:
                    annotated = np.hstack([annotated, colorize_depth(cached_depth)])

                cv2.imshow("Blind Assist - YOLOv8 + Metric Depth", annotated)
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    break
                elif key == ord("m"):
                    show_depth_map = not show_depth_map
                elif key == ord("s"):
                    muted = not muted
                    print(f"[AUDIO] {'Muted' if muted else 'Unmuted'}")
    except KeyboardInterrupt:
        print("\n[EXIT] Stopped by user.")
    finally:
        reader.stop()
        summarizer.stop()
        speaker.stop()
        if not args.no_gui:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
