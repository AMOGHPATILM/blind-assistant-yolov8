"""Lightweight metric depth estimation helper using Depth Anything V2 Metric Small."""

import time
from typing import Optional, Tuple

import cv2
import numpy as np
import torch

MODEL_IDS = {
    "indoor": "depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf",
    "outdoor": "depth-anything/Depth-Anything-V2-Metric-Outdoor-Small-hf",
}


class DepthEstimator:
    """Runs Depth Anything V2 Metric Small (FP16 on CUDA) to predict depth in meters."""

    def __init__(
        self,
        env: str = "indoor",
        device: str = "cuda",
        half: bool = True,
        min_dist: float = 0.3,
        max_dist: float = 20.0,
    ):
        if env not in MODEL_IDS:
            raise ValueError(f"env must be one of {list(MODEL_IDS.keys())}, got {env!r}")

        from PIL import Image
        from transformers import AutoImageProcessor, AutoModelForDepthEstimation

        self._Image = Image
        self.env = env
        self.model_id = MODEL_IDS[env]
        self.min_dist = float(min_dist)
        self.max_dist = float(max_dist)

        if device == "cpu" or not torch.cuda.is_available():
            self.device = torch.device("cpu")
            self.dtype = torch.float32
        else:
            self.device = torch.device("cuda:0" if str(device) == "0" else str(device))
            self.dtype = torch.float16 if half else torch.float32

        def _load_model(local_only: bool):
            proc = AutoImageProcessor.from_pretrained(self.model_id, local_files_only=local_only)
            try:
                mdl = AutoModelForDepthEstimation.from_pretrained(
                    self.model_id, dtype=self.dtype, local_files_only=local_only
                )
            except TypeError:
                mdl = AutoModelForDepthEstimation.from_pretrained(
                    self.model_id, torch_dtype=self.dtype, local_files_only=local_only
                )
            return proc, mdl

        # Prefer local cache first so startup is instant and works offline (e.g. phone hotspot/no internet)
        try:
            self.processor, self.model = _load_model(local_only=True)
        except Exception:
            self.processor, self.model = _load_model(local_only=False)

        self.model.to(self.device)
        self.model.eval()
        self.last_latency_ms = 0.0
        self.disabled = False

    def estimate(self, frame_bgr: np.ndarray) -> Optional[np.ndarray]:
        """Predict dense metric depth map (float32, meters) matching frame HxW."""
        if self.disabled or frame_bgr is None or frame_bgr.size == 0:
            return None

        t0 = time.perf_counter()
        try:
            h, w = frame_bgr.shape[:2]
            rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            pil_img = self._Image.fromarray(rgb)

            inputs = self.processor(images=pil_img, return_tensors="pt")
            prepared = {}
            for k, v in inputs.items():
                if torch.is_floating_point(v):
                    prepared[k] = v.to(device=self.device, dtype=self.dtype)
                else:
                    prepared[k] = v.to(device=self.device)

            with torch.inference_mode():
                outputs = self.model(**prepared)
                pred = outputs.predicted_depth
                pred = torch.nn.functional.interpolate(
                    pred.unsqueeze(1).float(),
                    size=(h, w),
                    mode="bicubic",
                    align_corners=False,
                ).squeeze(1).squeeze(0)
                depth_map = pred.cpu().numpy()

            self.last_latency_ms = (time.perf_counter() - t0) * 1000.0
            return depth_map
        except RuntimeError as e:
            msg = str(e).lower()
            if "out of memory" in msg and self.device.type == "cuda":
                print("[WARN] Depth model hit CUDA OOM; disabling depth estimation.")
                torch.cuda.empty_cache()
                self.disabled = True
            else:
                print(f"[WARN] Depth estimation failed: {e}")
            return None
        except Exception as e:
            print(f"[WARN] Depth estimation error: {e}")
            return None


def estimate_box_distance(
    depth_map: Optional[np.ndarray],
    xyxy: Tuple[float, float, float, float],
    min_dist: float = 0.3,
    max_dist: float = 20.0,
    crop_ratio: float = 0.5,
    percentile: float = 35.0,
) -> Optional[float]:
    """
    Estimate robust object distance (meters) from an inner crop of the bounding box.
    Uses a lower-median percentile to reduce background bleed behind edges.
    """
    if depth_map is None or depth_map.size == 0:
        return None

    h, w = depth_map.shape[:2]
    x1, y1, x2, y2 = map(float, xyxy)
    x1 = max(0.0, min(float(w - 1), x1))
    x2 = max(0.0, min(float(w), x2))
    y1 = max(0.0, min(float(h - 1), y1))
    y2 = max(0.0, min(float(h), y2))

    bw = x2 - x1
    bh = y2 - y1
    if bw < 2.0 or bh < 2.0:
        return None

    pad_x = bw * (1.0 - crop_ratio) * 0.5
    pad_y = bh * (1.0 - crop_ratio) * 0.5
    cx1 = int(round(x1 + pad_x))
    cx2 = int(round(x2 - pad_x))
    cy1 = int(round(y1 + pad_y))
    cy2 = int(round(y2 - pad_y))

    if cx2 <= cx1 or cy2 <= cy1:
        cx1, cx2 = int(x1), max(int(x1) + 1, int(x2))
        cy1, cy2 = int(y1), max(int(y1) + 1, int(y2))

    patch = depth_map[cy1:cy2, cx1:cx2]
    valid = patch[np.isfinite(patch) & (patch > 0.0)]
    if valid.size == 0:
        return None

    dist = float(np.percentile(valid, percentile))
    return max(min_dist, min(max_dist, dist))


class DistanceSmoother:
    """EMA smoother per (zone, class) key to reduce frame-to-frame distance jitter."""

    def __init__(self, alpha: float = 0.45, ttl_sec: float = 3.0):
        self.alpha = float(alpha)
        self.ttl_sec = float(ttl_sec)
        self._state = {}  # key -> (smoothed_dist, last_ts)

    def update(self, key: Tuple[str, str], value: Optional[float], now: Optional[float] = None) -> Optional[float]:
        if value is None:
            return None
        ts = time.time() if now is None else now
        prev = self._state.get(key)
        if prev is None or (ts - prev[1]) > self.ttl_sec:
            smoothed = float(value)
        else:
            smoothed = self.alpha * float(value) + (1.0 - self.alpha) * prev[0]
        self._state[key] = (smoothed, ts)
        return smoothed

    def prune(self, now: Optional[float] = None) -> None:
        ts = time.time() if now is None else now
        stale = [k for k, (_, last_ts) in self._state.items() if (ts - last_ts) > self.ttl_sec]
        for k in stale:
            del self._state[k]


def colorize_depth(depth_map: np.ndarray, max_vis_dist: float = 8.0) -> np.ndarray:
    """Colorize a metric depth map (closer = warm/bright, farther = cool/dark)."""
    clipped = np.clip(np.nan_to_num(depth_map, nan=max_vis_dist, posinf=max_vis_dist, neginf=0.0), 0.0, max_vis_dist)
    inv = (1.0 - (clipped / max(max_vis_dist, 1e-3))) * 255.0
    return cv2.applyColorMap(inv.astype(np.uint8), cv2.COLORMAP_TURBO)
