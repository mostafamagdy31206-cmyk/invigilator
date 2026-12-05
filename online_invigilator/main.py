import argparse
import csv
import glob
import os
import re
import shutil
import threading
import time
import uuid
import warnings
from collections import Counter, deque

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

import clip
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mediapipe as mp
import numpy as np
import torch
from PIL import Image
from ultralytics import YOLO

# Prevent PyTorch / OpenCV from fighting OpenVINO & MediaPipe for CPU threads
torch.set_num_threads(4)
cv2.setNumThreads(2)

# ==============================================================================
# 1. CONFIGURATION
# ==============================================================================
AUTO_EXPORT_OPENVINO = True
POSE_PT_PATH = "yolov8n-pose.pt"
OBJ_PT_PATH = "yolov8s-worldv2.pt"

POSE_IMG_SIZE = 384              # Fast OpenVINO CPU inference
OBJ_IMG_SIZE = 384               # Fast YOLO-World proposal pass
MP_INPUT_SIZE = (320, 240)       # Fast downscaled RGB input for FaceMesh
MP_HANDS_SIZE = (480, 360)       # Higher detail for single/both-hand & wrist stability
WRIST_SMOOTH_WIN = 5             # Smooths wrist/MCP points to reduce jitter when still
CAM_WIDTH, CAM_HEIGHT = 1280, 720
VIDEO_SOURCE = 0
FLIP_CAMERA = True               # Auto-disabled for video files / datasets

# Frame-Window Evaluation Settings (TN / FN per frame window, not per whole video)
EVAL_WINDOW_FRAMES = 30          # Number of frames per evaluation window
EVAL_WINDOW_STRIDE = 30          # Step size in frames (30 = non-overlapping windows)
CLEAN_WINDOW_MAX_ABNORMAL = 6    # Allows up to 6 noisy frames in a 30-frame window to remain TN

# Camera Obstruction
CAM_DARK_MEAN = 18.0
CAM_FLAT_STD = 10.0

# Person & Ghost-Limb Filtering
PERSON_CONF = 0.55
MIN_PERSON_AREA_RATIO = 0.04
C_MIN = 0.35

# Smoothing, Baseline Calibration & Hysteresis
CALIB_DELAY_FRAMES = 30          # Wait ~1s at start before collecting baseline samples
CALIB_FRAMES = 45                # Average over 45 frames while sitting in normal writing posture
MEDIAN_WIN = 5                   # 5-sample median filter before EMA
EMA_RHO = 0.50                   # EMA smoothing factor rho = 0.5
THETA_0 = 60.0                   # Base yaw angle threshold (degrees)

# Schmitt-Trigger Hysteresis Band (h) & Gap Tolerance (g frames)
HYST_ANGLE_BAND = 4.0
YAW_ASYM_THRESH = 16.0
HYST_ASYM_BAND = 4.0
PITCH_DOWN_THRESH = 0.450        # High threshold: ignores normal paper writing, catches deep tilt
POSE_PITCH_DOWN_THRESH = 0.48    # Delta over calibrated pose baseline; catches big head drop
HYST_PITCH_BAND = 0.045
HYST_GAP_FRAMES = 5              # Tolerates up to 5 brief tracking gaps before resetting state

# Iris Eye-Gaze Thresholds
GAZE_X_THRESH = 0.12
GAZE_Y_THRESH = 0.38             # Prevents normal paper reading from triggering EYES_DOWN
MIN_EYE_OPEN_RATIO = 0.17
MIN_EYE_WIDTH_PX = 10.0

# Low-Threshold Proposals + CLIP Verification (Phones & Calculators)
OBJ_PROPOSAL_CONF = 0.25
PHONE_POLL_INTERVAL = 0.25       # 4 Hz background detector
CLIP_PHONE_MIN_PROB = 0.68
CLIP_CALC_MIN_PROB = 0.42
PHONE_HIT_STREAK = 2
PHONE_HOLD_SEC = 0.60
CALC_SUPPRESS_SEC = 1.50

# Dwell-Time Thresholds (tau_crit in seconds) & Dataset Cheating Snapshots
TAU_HEAD_SEC = 0.40
TAU_PITCH_SEC = 2.20
TAU_GAZE_SEC = 0.55
TAU_HANDS_SEC = 2.10             # Cuts brief one-hand writing false alarms while catching hidden hands
TAU_PHONE_SEC = 0.40
TAU_ABSENCE_SEC = 0.40
TAU_MULTI_SEC = 0.35
TAU_CAM_BLOCKED_SEC = 0.40
SNAPSHOT_INTERVAL_SEC = 1.5
MAX_SNAPSHOTS_PER_EVENT = 5

# Outputs
EVENTS_CSV = "abnormal_events_timeline.csv"
SNAPSHOTS_CSV = "cheating_snapshots.csv"
EVAL_SUMMARY_CSV = "dataset_evaluation_summary.csv"
CONFUSION_MATRIX_PNG = "confusion_matrix.png"
METRICS_CHART_PNG = "evaluation_metrics.png"
SNAPSHOT_DIR = "snapshots"
VIDEO_EXTS = ("*.mp4", "*.avi", "*.mov", "*.mkv")

WORLD_PROPOSAL_CLASSES = [
    "smartphone", "cell phone", "back of a smartphone", "phone case",
    "calculator", "scientific calculator", "back of a calculator",
    "handheld electronic device",
]


# ==============================================================================
# 2. MODELS & GEOMETRIC HELPERS
# ==============================================================================
def ensure_openvino(pt_path: str, imgsz: int) -> str:
    ov_dir = f"{os.path.splitext(pt_path)[0]}_{imgsz}_openvino_model"
    if os.path.exists(ov_dir):
        return f"{ov_dir}/"
    if not AUTO_EXPORT_OPENVINO:
        return pt_path
    try:
        print(f"Exporting {pt_path} to OpenVINO at {imgsz}px (one-time CPU speedup)...")
        exported = str(YOLO(pt_path).export(format="openvino", imgsz=imgsz))
        if os.path.exists(exported) and os.path.abspath(exported) != os.path.abspath(ov_dir):
            if os.path.exists(ov_dir):
                shutil.rmtree(ov_dir)
            os.rename(exported, ov_dir)
        return f"{ov_dir}/"
    except Exception as exc:
        print(f"OpenVINO export skipped ({exc}). Using {pt_path}.")
        return pt_path


def load_phone_model() -> YOLO:
    model = YOLO(OBJ_PT_PATH)
    model.set_classes(WORLD_PROPOSAL_CLASSES)
    return model


def fmt_ts(sec: float) -> str:
    return f"{int(sec // 60):02d}:{sec % 60.0:04.1f}"


def safe_slug(text: str) -> str:
    return re.sub(r"[^a-zA-Z0-9_-]+", "_", text).strip("_") or "source"


def box_iou(a: np.ndarray, b: np.ndarray) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    if inter <= 0.0:
        return 0.0
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    return float(inter / (area_a + area_b - inter + 1e-6))


def is_camera_blocked(frame: np.ndarray) -> bool:
    gray = cv2.cvtColor(cv2.resize(frame, (128, 96), interpolation=cv2.INTER_NEAREST), cv2.COLOR_BGR2GRAY)
    return bool(gray.mean() < CAM_DARK_MEAN or gray.std() < CAM_FLAT_STD)


def angle_atan2(v0: np.ndarray, v1: np.ndarray, v2: np.ndarray, eps: float = 1e-6) -> float | None:
    u, w = v1 - v0, v2 - v0
    if np.linalg.norm(u) < eps or np.linalg.norm(w) < eps:
        return None
    cross_mag = abs(float(u[0] * w[1] - u[1] * w[0]))
    dot_val = float(np.dot(u, w))
    return float(np.degrees(np.arctan2(cross_mag, dot_val)))


def compute_pose_down_ratio(kxy: np.ndarray, kconf: np.ndarray) -> float | None:
    """Computes nose-to-head-reference vertical ratio from pose keypoints."""
    if kconf[0] < C_MIN:
        return None
    nose_y = float(kxy[0, 1])
    ref_ys = []
    if kconf[1] >= C_MIN and kconf[2] >= C_MIN:
        ref_ys.append(0.5 * (float(kxy[1, 1]) + float(kxy[2, 1])))
    if kconf[3] >= C_MIN and kconf[4] >= C_MIN:
        ref_ys.append(0.5 * (float(kxy[3, 1]) + float(kxy[4, 1])))
    if not ref_ys:
        return None
    head_ref_y = float(np.mean(ref_ys))
    scale_h = 0.0
    if kconf[5] >= C_MIN and kconf[6] >= C_MIN:
        sh_y = 0.5 * (float(kxy[5, 1]) + float(kxy[6, 1]))
        scale_h = abs(sh_y - head_ref_y)
    if scale_h < 20.0:
        scale_h = max(abs(nose_y - head_ref_y) * 3.0, 40.0)
    return (nose_y - head_ref_y) / (scale_h + 1e-6)


class WristStabilizer:
    """Smooths detected wrist and middle-MCP coordinates across frames to reduce jitter."""
    def __init__(self, win: int = WRIST_SMOOTH_WIN):
        self.win = win
        self.tracks: list[deque[tuple[float, float, float, float]]] = []

    def smooth(self, raw_pts: list[tuple[tuple[int, int], tuple[int, int]]]) -> list[tuple[tuple[int, int], tuple[int, int]]]:
        if not raw_pts:
            self.tracks.clear()
            return []

        used_tracks: set[int] = set()
        smoothed: list[tuple[tuple[int, int], tuple[int, int]]] = []

        for (wx, wy), (px, py) in raw_pts:
            best_idx = -1
            best_dist = 140.0
            for t_idx, buf in enumerate(self.tracks):
                if t_idx in used_tracks or not buf:
                    continue
                last_wx, last_wy, _, _ = buf[-1]
                d = float(np.hypot(wx - last_wx, wy - last_wy))
                if d < best_dist:
                    best_dist = d
                    best_idx = t_idx

            if best_idx < 0:
                buf: deque[tuple[float, float, float, float]] = deque(maxlen=self.win)
                self.tracks.append(buf)
                best_idx = len(self.tracks) - 1

            used_tracks.add(best_idx)
            buf = self.tracks[best_idx]
            buf.append((float(wx), float(wy), float(px), float(py)))

            avg_wx = int(round(float(np.mean([item[0] for item in buf]))))
            avg_wy = int(round(float(np.mean([item[1] for item in buf]))))
            avg_px = int(round(float(np.mean([item[2] for item in buf]))))
            avg_py = int(round(float(np.mean([item[3] for item in buf]))))
            smoothed.append(((avg_wx, avg_wy), (avg_px, avg_py)))

        self.tracks = [t for idx, t in enumerate(self.tracks) if idx in used_tracks]
        return smoothed


class ClipDeviceVerifier:
    """CLIP verifier for distinguishing phones from calculators and non-device objects."""
    def __init__(self):
        print("Loading CLIP ViT-B/32 for phone & calculator verification...")
        self.model, self.preprocess = clip.load("ViT-B/32", device="cpu")
        self.model.eval()

        phone_prompts = [
            "a close-up photo of a smartphone",
            "a mobile phone screen",
            "the back of a smartphone with camera lenses",
            "a phone case with a camera bump on the back",
            "the back of an iphone or android phone",
        ]
        calc_prompts = [
            "a close-up photo of a scientific calculator",
            "a casio scientific calculator with many small buttons",
            "the plain white or grey plastic back of a scientific calculator",
            "the smooth back cover of a pocket calculator",
        ]
        other_prompts = [
            "an empty human hand or fingers",
            "a sheet of paper, book, or notebook",
            "a desk, wall, or room background",
            "a pen, pencil, or mug",
        ]

        with torch.no_grad():
            def encode(prompts):
                feat = self.model.encode_text(clip.tokenize(prompts))
                return feat / feat.norm(dim=-1, keepdim=True)

            self.phone_feat = encode(phone_prompts)
            self.calc_feat = encode(calc_prompts)
            self.other_feat = encode(other_prompts)

    def classify_batch(self, frame: np.ndarray, boxes: list[np.ndarray]) -> list[tuple[str, float]]:
        results: list[tuple[str, float]] = [("other", 1.0)] * len(boxes)
        h, w = frame.shape[:2]
        tensors, valid_map = [], []
        for i, box in enumerate(boxes):
            x1, y1, x2, y2 = box.astype(int)
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w, x2), min(h, y2)
            if (x2 - x1) < 18 or (y2 - y1) < 18:
                continue
            crop_rgb = cv2.cvtColor(frame[y1:y2, x1:x2], cv2.COLOR_BGR2RGB)
            tensors.append(self.preprocess(Image.fromarray(crop_rgb)))
            valid_map.append(i)
        if not tensors:
            return results

        batch = torch.stack(tensors)
        with torch.no_grad():
            img_feats = self.model.encode_image(batch)
            img_feats = img_feats / img_feats.norm(dim=-1, keepdim=True)
            p_sims = (img_feats @ self.phone_feat.T).max(dim=1).values * 100.0
            c_sims = (img_feats @ self.calc_feat.T).max(dim=1).values * 100.0
            o_sims = (img_feats @ self.other_feat.T).max(dim=1).values * 100.0
            probs = torch.softmax(torch.stack([p_sims, c_sims, o_sims], dim=1), dim=1).cpu().numpy()

        for row_idx, orig_idx in enumerate(valid_map):
            p_prob, c_prob, o_prob = (float(probs[row_idx, j]) for j in range(3))
            if o_prob >= max(p_prob, c_prob):
                results[orig_idx] = ("other", o_prob)
            elif c_prob >= CLIP_CALC_MIN_PROB and c_prob >= p_prob * 0.85:
                results[orig_idx] = ("calc", c_prob)
            elif p_prob >= CLIP_PHONE_MIN_PROB:
                results[orig_idx] = ("phone", p_prob)
        return results


def filter_valid_people(boxes, confs, all_xy, all_conf, frame_area: float) -> list[int]:
    candidates = []
    for i, (box, conf) in enumerate(zip(boxes, confs)):
        area = (box[2] - box[0]) * (box[3] - box[1])
        has_upper_body = any(all_conf[i][k] >= C_MIN for k in (0, 1, 2, 3, 4, 5, 6))
        if conf >= PERSON_CONF and area >= frame_area * MIN_PERSON_AREA_RATIO and has_upper_body:
            candidates.append((i, area, box))

    candidates.sort(key=lambda x: x[1], reverse=True)
    kept = []
    for idx, area, box in candidates:
        duplicate = False
        for _, _, kbox in kept:
            if box_iou(box, kbox) > 0.40:
                duplicate = True
                break
            x1, y1 = max(box[0], kbox[0]), max(box[1], kbox[1])
            x2, y2 = min(box[2], kbox[2]), min(box[3], kbox[3])
            if (max(0.0, x2 - x1) * max(0.0, y2 - y1)) / (area + 1e-6) > 0.65:
                duplicate = True
                break
        if not duplicate:
            kept.append((idx, area, box))
    return [k[0] for k in kept]


# ==============================================================================
# 3. THROTTLED ASYNC DEVICE DETECTOR
# ==============================================================================
def detect_devices(
    obj_model: YOLO,
    verifier: ClipDeviceVerifier,
    frame: np.ndarray,
) -> tuple[list[tuple[np.ndarray, str]], list[tuple[np.ndarray, str]]]:
    phones, calcs = [], []
    res = obj_model.predict(
        frame, imgsz=OBJ_IMG_SIZE, conf=OBJ_PROPOSAL_CONF, iou=0.45, device="cpu", verbose=False
    )[0]
    if res.boxes is not None and len(res.boxes) > 0:
        raw_boxes = res.boxes.xyxy.cpu().numpy()
        raw_confs = res.boxes.conf.cpu().numpy()
        order = np.argsort(-raw_confs)
        dedup_boxes: list[np.ndarray] = []
        for i in order:
            b = raw_boxes[i]
            if not any(box_iou(b, kept) > 0.45 for kept in dedup_boxes):
                dedup_boxes.append(b)
            if len(dedup_boxes) >= 4:
                break

        preds = verifier.classify_batch(frame, dedup_boxes)
        for box, (cls_name, prob) in zip(dedup_boxes, preds):
            if cls_name == "calc":
                calcs.append((box, f"CALC ({prob * 100:.0f}%)"))
            elif cls_name == "phone":
                phones.append((box, f"PHONE ({prob * 100:.0f}%)"))

    phones = [(p, lbl) for p, lbl in phones if not any(box_iou(p, c) > 0.20 for c, _ in calcs)]
    return phones, calcs


class AsyncDeviceWorker:
    """Runs at 4 Hz in the background for phones and calculators during live feeds."""
    def __init__(self, obj_model: YOLO, verifier: ClipDeviceVerifier):
        self.model = obj_model
        self.verifier = verifier
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._frame: np.ndarray | None = None
        self.phones: list[tuple[np.ndarray, str]] = []
        self.calcs: list[tuple[np.ndarray, str]] = []
        self._recent_calcs: list[tuple[np.ndarray, float]] = []
        self._p_streak = 0
        self._p_last_hit = 0.0
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def submit(self, frame: np.ndarray):
        with self._lock:
            self._frame = frame

    def get(self) -> tuple[list[tuple[np.ndarray, str]], list[tuple[np.ndarray, str]]]:
        with self._lock:
            return list(self.phones), list(self.calcs)

    def _loop(self):
        while not self._stop.is_set():
            t0 = time.perf_counter()
            with self._lock:
                frame = self._frame.copy() if self._frame is not None else None
                self._frame = None
            if frame is None:
                time.sleep(0.02)
                continue

            raw_phones, calcs = detect_devices(self.model, self.verifier, frame)
            now = time.perf_counter()

            self._recent_calcs = [(b, ts) for b, ts in self._recent_calcs if now - ts <= CALC_SUPPRESS_SEC]
            for cb, _ in calcs:
                self._recent_calcs.append((cb, now))

            phones = [
                (p, lbl) for p, lbl in raw_phones
                if not any(box_iou(p, cb) > 0.20 for cb, _ in self._recent_calcs)
            ]

            if phones:
                self._p_streak += 1
                if self._p_streak >= PHONE_HIT_STREAK:
                    self._p_last_hit = now
                    confirmed_p = phones
                else:
                    confirmed_p = []
            else:
                self._p_streak = 0
                confirmed_p = self.phones if (now - self._p_last_hit <= PHONE_HOLD_SEC) else []

            with self._lock:
                self.phones, self.calcs = confirmed_p, calcs

            sleep_time = PHONE_POLL_INTERVAL - (time.perf_counter() - t0)
            if sleep_time > 0:
                time.sleep(sleep_time)

    def close(self):
        self._stop.set()
        self._thread.join(timeout=2.0)


# ==============================================================================
# 4. EVENT LOGGER, HYSTERESIS STATE MACHINE & DWELL TIMER
# ==============================================================================
class HysteresisDetector:
    def __init__(self, band: float, gap_frames: int = HYST_GAP_FRAMES):
        self.half_band = 0.5 * band
        self.gap_frames = gap_frames
        self.state = False
        self.below_cnt = 0

    def reset(self):
        self.state = False
        self.below_cnt = 0

    def update(self, value: float, threshold: float) -> bool:
        theta_plus = threshold + self.half_band
        theta_minus = threshold - self.half_band
        if value >= theta_minus:
            self.below_cnt = 0
        else:
            self.below_cnt += 1

        if value >= theta_plus:
            self.state = True
        elif self.below_cnt >= self.gap_frames:
            self.state = False
        return self.state


class EventLogger:
    def __init__(self, source_label: str, save_to_disk: bool = False):
        self.source_label = source_label
        self.source_slug = safe_slug(os.path.splitext(source_label)[0])
        self.save_to_disk = save_to_disk
        self.events: list[dict] = []
        self.snapshots: list[dict] = []
        if self.save_to_disk:
            os.makedirs(SNAPSHOT_DIR, exist_ok=True)
            if not os.path.exists(EVENTS_CSV):
                with open(EVENTS_CSV, "w", newline="") as f:
                    csv.writer(f).writerow([
                        "source", "event_id", "behavior", "start_frame", "confirm_frame",
                        "end_frame", "start_time", "confirm_time", "end_time", "duration_sec", "snapshot",
                    ])
            if not os.path.exists(SNAPSHOTS_CSV):
                with open(SNAPSHOTS_CSV, "w", newline="") as f:
                    csv.writer(f).writerow([
                        "source", "event_id", "behavior", "frame", "time", "snapshot_idx", "path",
                    ])

    def save_periodic_snapshot(
        self, event_id: str, behavior: str, snap_idx: int, frame: np.ndarray, f_idx: int = 0, t_sec: float = 0.0
    ) -> str:
        if not self.save_to_disk or frame is None or frame.size == 0:
            return ""
        fname = f"{self.source_slug}_{event_id}_{behavior.lower()}_f{f_idx}_s{snap_idx}.jpg"
        path = os.path.join(SNAPSHOT_DIR, fname)
        cv2.imwrite(path, frame)
        rec = {
            "source": self.source_label,
            "event_id": event_id,
            "behavior": behavior,
            "frame": f_idx,
            "time": fmt_ts(t_sec),
            "snapshot_idx": snap_idx,
            "path": path,
        }
        self.snapshots.append(rec)
        with open(SNAPSHOTS_CSV, "a", newline="") as f:
            csv.writer(f).writerow([
                rec["source"], rec["event_id"], rec["behavior"],
                rec["frame"], rec["time"], rec["snapshot_idx"], rec["path"],
            ])
        return path

    def log(self, ev: dict):
        self.events.append(ev)
        if self.save_to_disk:
            with open(EVENTS_CSV, "a", newline="") as f:
                csv.writer(f).writerow([
                    self.source_label, ev["event_id"], ev["behavior"],
                    ev["start_frame"], ev["confirm_frame"], ev["end_frame"],
                    ev["start_time"], ev["confirm_time"], ev["end_time"],
                    f"{ev['duration_sec']:.2f}", ev.get("snapshot", ""),
                ])


class DwellTimer:
    def __init__(self, tau_crit: float, gap_frames: int = HYST_GAP_FRAMES):
        self.tau_crit = tau_crit
        self.gap_frames = gap_frames
        self.tau = 0.0
        self.clear_cnt = 0
        self.label = ""
        self.event_id: str | None = None
        self.start_f = self.confirm_f = 0
        self.start_t = self.confirm_t = 0.0
        self.last_snap_t = 0.0
        self.snap_cnt = 0
        self.first_snap_path = ""

    def update(self, active: bool, label: str, dt: float, t: float, f_idx: int, frame: np.ndarray, logger: EventLogger):
        if active:
            if self.tau == 0.0:
                self.start_f, self.start_t = f_idx, t
            self.label = label
            self.clear_cnt = 0
            self.tau += dt
        else:
            self.clear_cnt += 1
            if self.clear_cnt >= self.gap_frames:
                self.flush(logger, f_idx, t)
                return False, 0.0, ""

        confirmed = self.tau >= self.tau_crit
        if confirmed:
            if self.event_id is None:
                self.event_id = uuid.uuid4().hex[:8]
                self.confirm_f, self.confirm_t = f_idx, t
                self.snap_cnt = 1
                self.last_snap_t = t
                self.first_snap_path = logger.save_periodic_snapshot(
                    self.event_id, self.label, 1, frame, f_idx=f_idx, t_sec=t
                )
            elif (
                self.snap_cnt < MAX_SNAPSHOTS_PER_EVENT
                and (t - self.last_snap_t) >= SNAPSHOT_INTERVAL_SEC
            ):
                self.snap_cnt += 1
                self.last_snap_t = t
                logger.save_periodic_snapshot(
                    self.event_id, self.label, self.snap_cnt, frame, f_idx=f_idx, t_sec=t
                )
        return confirmed, self.tau, self.label

    def flush(self, logger: EventLogger, end_f: int, end_t: float):
        if self.event_id is not None:
            logger.log({
                "event_id": self.event_id,
                "behavior": self.label,
                "start_frame": self.start_f,
                "confirm_frame": self.confirm_f,
                "end_frame": end_f,
                "start_time": fmt_ts(self.start_t),
                "confirm_time": fmt_ts(self.confirm_t),
                "end_time": fmt_ts(end_t),
                "duration_sec": self.tau,
                "snapshot": self.first_snap_path,
            })
            self.event_id = None
            self.first_snap_path = ""
        self.tau = 0.0
        self.clear_cnt = 0
        self.label = ""


# ==============================================================================
# 5. HEAD POSE & FACE MESH ANALYZERS
# ==============================================================================
class HeadPoseAnalyzer:
    def __init__(self):
        self.reset()

    def reset(self):
        self.calibrated = False
        self.warmup_cnt = 0
        self.cal_asym: list[float] = []
        self.base_asym = 0.0
        self.max_ang_buf: deque[float] = deque(maxlen=MEDIAN_WIN)
        self.asym_buf: deque[float] = deque(maxlen=MEDIAN_WIN)
        self.ema_max_ang: float | None = None
        self.ema_asym: float | None = None
        self.hyst_ang = HysteresisDetector(HYST_ANGLE_BAND, HYST_GAP_FRAMES)
        self.hyst_asym = HysteresisDetector(HYST_ASYM_BAND, HYST_GAP_FRAMES)

    def _smooth(self, buf: deque, ema_val: float | None, val: float) -> float:
        buf.append(val)
        med = float(np.median(buf))
        return med if ema_val is None else (EMA_RHO * med + (1.0 - EMA_RHO) * ema_val)

    def _eval_triangle(
        self, nose: np.ndarray, p_l: np.ndarray, p_r: np.ndarray, flipped: bool, tag: str
    ) -> tuple[bool, str, str]:
        p1, p2 = (p_l, p_r) if p_l[0] <= p_r[0] else (p_r, p_l)
        t1, t2 = angle_atan2(p1, nose, p2), angle_atan2(p2, nose, p1)
        axis = p2 - p1
        if t1 is None or t2 is None or float(np.linalg.norm(axis)) < 5.0:
            return False, "", "OK"

        max_ang = max(t1, t2)
        asym = t1 - t2

        if not self.calibrated:
            if self.warmup_cnt < CALIB_DELAY_FRAMES:
                self.warmup_cnt += 1
                return False, "", f"WARMUP ({self.warmup_cnt}/{CALIB_DELAY_FRAMES})"
            self.cal_asym.append(asym)
            if len(self.cal_asym) >= CALIB_FRAMES:
                self.base_asym = float(np.median(self.cal_asym))
                self.calibrated = True
            return False, "", f"CALIB ({len(self.cal_asym)}/{CALIB_FRAMES})"

        self.ema_max_ang = self._smooth(self.max_ang_buf, self.ema_max_ang, max_ang)
        self.ema_asym = self._smooth(self.asym_buf, self.ema_asym, asym - self.base_asym)

        ang_flag = self.hyst_ang.update(self.ema_max_ang, THETA_0)
        asym_flag = self.hyst_asym.update(abs(self.ema_asym), YAW_ASYM_THRESH)

        if ang_flag or asym_flag:
            mid = 0.5 * (p1 + p2)
            proj = float(np.dot(nose - mid, axis))
            lbl = ("LOOKING_RIGHT" if proj >= 0 else "LOOKING_LEFT") if flipped else ("LOOKING_LEFT" if proj >= 0 else "LOOKING_RIGHT")
            return True, lbl, f"{lbl} [{tag} {self.ema_max_ang:.0f}d a:{self.ema_asym:+.0f}]"

        return False, "", f"OK [{tag} {self.ema_max_ang:.0f}d a:{self.ema_asym:+.0f}]"

    def evaluate(self, kxy: np.ndarray, kconf: np.ndarray, flipped: bool) -> tuple[bool, str, str]:
        nose_ok = kconf[0] >= C_MIN
        eyes_ok = kconf[1] >= C_MIN and kconf[2] >= C_MIN
        ears_ok = kconf[3] >= C_MIN and kconf[4] >= C_MIN
        shoulders_ok = kconf[5] >= C_MIN and kconf[6] >= C_MIN

        if nose_ok and eyes_ok:
            return self._eval_triangle(kxy[0], kxy[1], kxy[2], flipped, "E")
        if nose_ok and ears_ok:
            return self._eval_triangle(kxy[0], kxy[3], kxy[4], flipped, "A")
        if shoulders_ok and self.calibrated:
            return True, "LOOKING_BACKWARD", "LOOKING_BACKWARD"
        return False, "", "OCCLUDED"


class FaceMeshAnalyzer:
    def __init__(self):
        self.reset()

    def reset(self):
        self.calibrated = False
        self.warmup_cnt = 0
        self.cal_x, self.cal_y, self.cal_p = [], [], []
        self.base_x, self.base_y, self.base_p = 0.5, 0.5, 0.20
        self.x_buf: deque[float] = deque(maxlen=MEDIAN_WIN)
        self.y_buf: deque[float] = deque(maxlen=MEDIAN_WIN)
        self.p_buf: deque[float] = deque(maxlen=MEDIAN_WIN)
        self.ema_x = self.ema_y = self.ema_p = None
        self.hyst_pitch = HysteresisDetector(HYST_PITCH_BAND, HYST_GAP_FRAMES)

    def evaluate(
        self, lms, w: int, h: int, flipped: bool
    ) -> tuple[bool, bool, str, tuple[int, int] | None, tuple[int, int] | None]:
        forehead_y = lms[10].y * h
        chin_y = lms[152].y * h
        nose_y = lms[1].y * h
        eye_mid_y = 0.5 * (lms[33].y + lms[263].y) * h
        face_h = chin_y - forehead_y
        pitch_ratio = (nose_y - eye_mid_y) / (face_h + 1e-6) if face_h > 8.0 else None

        l_x1, l_x2 = lms[33].x * w, lms[133].x * w
        r_x1, r_x2 = lms[362].x * w, lms[263].x * w
        l_min_x, l_max_x = (l_x1, l_x2) if l_x1 <= l_x2 else (l_x2, l_x1)
        r_min_x, r_max_x = (r_x1, r_x2) if r_x1 <= r_x2 else (r_x2, r_x1)
        l_w, r_w = l_max_x - l_min_x, r_max_x - r_min_x

        l_top_y, l_bot_y = lms[159].y * h, lms[145].y * h
        r_top_y, r_bot_y = lms[386].y * h, lms[374].y * h
        l_h, r_h = abs(l_bot_y - l_top_y), abs(r_bot_y - r_top_y)

        l_ix, l_iy = lms[468].x * w, lms[468].y * h
        r_ix, r_iy = lms[473].x * w, lms[473].y * h

        open_ratio = 0.5 * ((l_h / (l_w + 1e-6)) + (r_h / (r_w + 1e-6)))
        eyes_valid = (open_ratio >= MIN_EYE_OPEN_RATIO) and (0.5 * (l_w + r_w) >= MIN_EYE_WIDTH_PX)

        gx = 0.5 * (((l_ix - l_min_x) / (l_w + 1e-6)) + ((r_ix - r_min_x) / (r_w + 1e-6))) if eyes_valid else None
        gy = 0.5 * (((l_iy - min(l_top_y, l_bot_y)) / (l_h + 1e-6)) + ((r_iy - min(r_top_y, r_bot_y)) / (r_h + 1e-6))) if eyes_valid else None
        l_px = (int(l_ix), int(l_iy)) if eyes_valid else None
        r_px = (int(r_ix), int(r_iy)) if eyes_valid else None

        if not self.calibrated:
            if self.warmup_cnt < CALIB_DELAY_FRAMES:
                self.warmup_cnt += 1
                return False, False, "", l_px, r_px
            if pitch_ratio is not None:
                self.cal_p.append(pitch_ratio)
            if gx is not None and gy is not None:
                self.cal_x.append(gx)
                self.cal_y.append(gy)
            if len(self.cal_p) >= CALIB_FRAMES and len(self.cal_x) >= CALIB_FRAMES:
                self.base_p = float(np.median(self.cal_p))
                self.base_x = float(np.median(self.cal_x))
                self.base_y = float(np.median(self.cal_y))
                self.calibrated = True
            return False, False, "", l_px, r_px

        looking_down = False
        if pitch_ratio is not None:
            self.p_buf.append(pitch_ratio - self.base_p)
            mp_val = float(np.median(self.p_buf))
            self.ema_p = mp_val if self.ema_p is None else (EMA_RHO * mp_val + (1.0 - EMA_RHO) * self.ema_p)
            looking_down = self.hyst_pitch.update(self.ema_p, PITCH_DOWN_THRESH)

        gaze_abn, gaze_lbl = False, ""
        if eyes_valid and gx is not None and gy is not None:
            self.x_buf.append(gx - self.base_x)
            self.y_buf.append(gy - self.base_y)
            mx, my = float(np.median(self.x_buf)), float(np.median(self.y_buf))
            self.ema_x = mx if self.ema_x is None else (EMA_RHO * mx + (1.0 - EMA_RHO) * self.ema_x)
            self.ema_y = my if self.ema_y is None else (EMA_RHO * my + (1.0 - EMA_RHO) * self.ema_y)

            if abs(self.ema_x) >= GAZE_X_THRESH or abs(self.ema_y) >= GAZE_Y_THRESH:
                if abs(self.ema_x) / GAZE_X_THRESH >= abs(self.ema_y) / GAZE_Y_THRESH:
                    gaze_lbl = ("EYES_RIGHT" if self.ema_x > 0 else "EYES_LEFT") if flipped else ("EYES_LEFT" if self.ema_x > 0 else "EYES_RIGHT")
                    gaze_abn = True
                elif not looking_down:
                    gaze_lbl = "EYES_DOWN" if self.ema_y > 0 else "EYES_UP"
                    gaze_abn = True

        return looking_down, gaze_abn, gaze_lbl, l_px, r_px


# ==============================================================================
# 6. MAIN RUNNER (Optimized Interleaved Pipeline)
# ==============================================================================
def open_video_source(source: int | str) -> cv2.VideoCapture:
    if isinstance(source, int) and os.name == "nt":
        cap = cv2.VideoCapture(source, cv2.CAP_DSHOW)
    else:
        cap = cv2.VideoCapture(source)
    if isinstance(source, int) and cap.isOpened():
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAM_WIDTH)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAM_HEIGHT)
        cap.set(cv2.CAP_PROP_FPS, 30)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    return cap


def render_annotated_frame(
    base_frame: np.ndarray,
    w: int,
    h: int,
    valid_idxs: list[int],
    boxes: np.ndarray | None,
    head_abn: bool,
    last_looking_down: bool,
    pose_down_flag: bool,
    status_txt: str,
    last_hand_pts: list[tuple[tuple[int, int], tuple[int, int]]],
    last_iris_pts: tuple[tuple[int, int] | None, tuple[int, int] | None],
    last_gaze_abn: bool,
    calcs: list[tuple[np.ndarray, str]],
    phones: list[tuple[np.ndarray, str]],
    alerts: list[str],
    stream_t: float,
    frame_cnt: int,
    fps_ema: float,
) -> np.ndarray:
    vis = base_frame.copy()
    if boxes is not None and len(boxes) > 0:
        for idx in valid_idxs:
            sx1, sy1, sx2, sy2 = boxes[idx].astype(int)
            if idx == valid_idxs[0]:
                col = (0, 0, 255) if (head_abn or last_looking_down or pose_down_flag) else (0, 255, 0)
                cv2.rectangle(vis, (sx1, sy1), (sx2, sy2), col, 2)
                if status_txt:
                    cv2.putText(vis, status_txt, (max(10, sx1), max(28, sy1 - 8)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.55, col, 2)
            else:
                cv2.rectangle(vis, (sx1, sy1), (sx2, sy2), (0, 0, 255), 2)

    for w_pt, p_pt in last_hand_pts:
        cv2.circle(vis, w_pt, 5, (0, 255, 0), -1)
        cv2.circle(vis, p_pt, 4, (0, 255, 255), -1)
        cv2.line(vis, w_pt, p_pt, (0, 255, 0), 2)

    l_px, r_px = last_iris_pts
    if l_px and r_px:
        g_col = (0, 0, 255) if (last_gaze_abn or last_looking_down) else (255, 0, 255)
        cv2.circle(vis, l_px, 3, g_col, -1)
        cv2.circle(vis, r_px, 3, g_col, -1)

    for cb, clbl in calcs:
        x1, y1, x2, y2 = cb.astype(int)
        cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 200, 0), 2)
        cv2.putText(vis, clbl, (x1, max(20, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (0, 200, 0), 2)
    for pb, plbl in phones:
        x1, y1, x2, y2 = pb.astype(int)
        cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 0, 255), 3)
        cv2.putText(vis, plbl, (x1, max(22, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 0, 255), 2)

    if alerts:
        cv2.rectangle(vis, (0, 0), (w, 46), (0, 0, 200), -1)
        cv2.putText(vis, f"ERROR [{fmt_ts(stream_t)} F:{frame_cnt}]: " + " | ".join(alerts), (12, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
    else:
        cv2.rectangle(vis, (8, 8), (500, 40), (0, 0, 0), -1)
        cv2.putText(vis, f"T:{fmt_ts(stream_t)} F:{frame_cnt} | FPS:{fps_ema:.1f} | 'c':Calib 'q':Quit",
                    (14, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 255, 0), 2)
    return vis


def run_on_source(
    source: int | str,
    pose_model: YOLO,
    obj_model: YOLO,
    verifier: ClipDeviceVerifier,
    show_window: bool = True,
    flip_camera: bool = False,
    save_evidence: bool = False,
    check_hands_visibility: bool = True,
    check_pitch_down: bool = True,
    record_frame_flags: bool = False,
) -> tuple[list[dict], float, list[int]]:
    is_live_cam = isinstance(source, int)
    logger = EventLogger(os.path.basename(source) if not is_live_cam else "webcam", save_to_disk=save_evidence)
    async_dev = AsyncDeviceWorker(obj_model, verifier) if is_live_cam else None
    mp_hands = mp.solutions.hands.Hands(
        static_image_mode=False, max_num_hands=2, model_complexity=0,
        min_detection_confidence=0.35, min_tracking_confidence=0.35,
    )
    mp_face_mesh = mp.solutions.face_mesh.FaceMesh(
        static_image_mode=False, max_num_faces=1, refine_landmarks=True,
        min_detection_confidence=0.4, min_tracking_confidence=0.4,
    )

    head_analyzer = HeadPoseAnalyzer()
    face_analyzer = FaceMeshAnalyzer()
    wrist_stabilizer = WristStabilizer(WRIST_SMOOTH_WIN)
    hyst_pose_pitch = HysteresisDetector(HYST_PITCH_BAND, HYST_GAP_FRAMES)
    cal_pose_down: list[float] = []
    base_pose_down: float | None = None
    pose_warmup_cnt = 0

    t_cam = DwellTimer(TAU_CAM_BLOCKED_SEC)
    t_phone = DwellTimer(TAU_PHONE_SEC)
    t_hands = DwellTimer(TAU_HANDS_SEC)
    t_head = DwellTimer(TAU_HEAD_SEC)
    t_pitch = DwellTimer(TAU_PITCH_SEC)
    t_gaze = DwellTimer(TAU_GAZE_SEC)
    t_absent = DwellTimer(TAU_ABSENCE_SEC)
    t_multi = DwellTimer(TAU_MULTI_SEC)

    cap = open_video_source(source)
    if not cap.isOpened():
        print(f"Error: Could not open {source}")
        if async_dev:
            async_dev.close()
        mp_hands.close()
        mp_face_mesh.close()
        return [], 0.0, []

    vid_fps = cap.get(cv2.CAP_PROP_FPS)
    vid_fps = vid_fps if (vid_fps and 1.0 < vid_fps <= 120.0) else 30.0

    last_num_hands = 2
    last_hand_pts: list[tuple[tuple[int, int], tuple[int, int]]] = []
    last_looking_down = False
    last_gaze_abn, last_gaze_lbl = False, ""
    last_iris_pts: tuple[tuple[int, int] | None, tuple[int, int] | None] = (None, None)
    last_phones: list[tuple[np.ndarray, str]] = []
    last_calcs: list[tuple[np.ndarray, str]] = []
    frame_abnormal_flags: list[int] = []

    prev_wall = time.perf_counter()
    stream_t = fps_ema = 0.0
    frame_cnt = bench_frames = 0
    bench_start = None

    try:
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            if flip_camera:
                frame = cv2.flip(frame, 1)

            h, w = frame.shape[:2]
            now_wall = time.perf_counter()
            wall_dt = max(now_wall - prev_wall, 1e-6)
            prev_wall = now_wall
            frame_cnt += 1

            dt = (1.0 / vid_fps) if not is_live_cam else wall_dt
            stream_t += dt
            fps_ema = (1.0 / wall_dt) if fps_ema == 0.0 else (0.15 / wall_dt + 0.85 * fps_ema)
            if frame_cnt > 10:
                bench_start = bench_start or now_wall
                bench_frames += 1

            # 1. Camera Blocked Check
            blocked = is_camera_blocked(frame)
            if blocked:
                cam_conf, cam_tau, _ = t_cam.update(True, "CAMERA_BLOCKED", dt, stream_t, frame_cnt, frame, logger)
                for tm in (t_phone, t_hands, t_head, t_pitch, t_gaze, t_absent, t_multi):
                    tm.update(False, "", dt, stream_t, frame_cnt, frame, logger)
                if record_frame_flags:
                    frame_abnormal_flags.append(1 if cam_conf else 0)
                if show_window:
                    col = (0, 0, 200) if cam_conf else (0, 140, 255)
                    vis = frame.copy()
                    cv2.rectangle(vis, (0, 0), (w, 44), col, -1)
                    cv2.putText(vis, f"ERROR: CAMERA BLOCKED ({cam_tau:.1f}s)", (14, 29),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 2)
                    cv2.imshow("Exam Proctoring", vis)
                    if (cv2.waitKey(1) & 0xFF) == ord("q"):
                        break
                continue
            t_cam.update(False, "CAMERA_BLOCKED", dt, stream_t, frame_cnt, frame, logger)

            # 2. OpenVINO Pose (384px) & Ghost-Limb-Filtered Person Count
            res = pose_model.predict(frame, imgsz=POSE_IMG_SIZE, device="cpu", verbose=False)[0]
            valid_idxs = []
            boxes = None
            if res.boxes is not None and res.keypoints is not None and len(res.boxes) > 0:
                boxes = res.boxes.xyxy.cpu().numpy()
                confs = res.boxes.conf.cpu().numpy()
                all_xy = res.keypoints.xy.cpu().numpy()
                all_conf = res.keypoints.conf.cpu().numpy()
                valid_idxs = filter_valid_people(boxes, confs, all_xy, all_conf, float(w * h))

            num_people = len(valid_idxs)
            face_visible = False
            head_abn = False
            head_lbl = ""
            status_txt = ""
            pose_down_flag = False

            for idx in valid_idxs:
                kxy, kconf = all_xy[idx], all_conf[idx]
                if any(kconf[k] >= C_MIN for k in (0, 1, 2, 3, 4)):
                    face_visible = True

                if idx == valid_idxs[0]:
                    head_abn, head_lbl, status_txt = head_analyzer.evaluate(kxy, kconf, flip_camera)
                    pose_ratio = compute_pose_down_ratio(kxy, kconf)
                    if pose_ratio is not None:
                        if base_pose_down is None:
                            if pose_warmup_cnt < CALIB_DELAY_FRAMES:
                                pose_warmup_cnt += 1
                            else:
                                cal_pose_down.append(pose_ratio)
                                if len(cal_pose_down) >= CALIB_FRAMES:
                                    base_pose_down = float(np.median(cal_pose_down))
                        else:
                            pose_down_flag = hyst_pose_pitch.update(
                                pose_ratio - base_pose_down, POSE_PITCH_DOWN_THRESH
                            )

            # 3. Phone & Calculator Detection (4Hz Background on Live Cam / Cached Every 3rd Video Frame)
            if async_dev:
                async_dev.submit(frame)
                phones, calcs = async_dev.get()
            else:
                if frame_cnt % 3 == 1:
                    last_phones, last_calcs = detect_devices(obj_model, verifier, frame)
                phones, calcs = last_phones, last_calcs

            # 4. Enhanced Hands/Wrist Detection
            if frame_cnt % 2 == 0:
                rgb_hands = cv2.cvtColor(
                    cv2.resize(frame, MP_HANDS_SIZE, interpolation=cv2.INTER_LINEAR), cv2.COLOR_BGR2RGB
                )
                hand_res = mp_hands.process(rgb_hands)
                raw_hand_pts: list[tuple[tuple[int, int], tuple[int, int]]] = []
                if hand_res.multi_hand_landmarks:
                    last_num_hands = len(hand_res.multi_hand_landmarks)
                    for hlms in hand_res.multi_hand_landmarks:
                        w_pt = (int(hlms.landmark[0].x * w), int(hlms.landmark[0].y * h))
                        p_pt = (int(hlms.landmark[9].x * w), int(hlms.landmark[9].y * h))
                        raw_hand_pts.append((w_pt, p_pt))
                else:
                    last_num_hands = 0
                last_hand_pts = wrist_stabilizer.smooth(raw_hand_pts)

            # 5. Interleaved Face Mesh (Odd frames: LOOKING_DOWN + Iris Eye-Gaze)
            if num_people == 1 and face_visible and not head_abn:
                if frame_cnt % 2 == 1:
                    rgb_small = cv2.cvtColor(
                        cv2.resize(frame, MP_INPUT_SIZE, interpolation=cv2.INTER_NEAREST), cv2.COLOR_BGR2RGB
                    )
                    fm_res = mp_face_mesh.process(rgb_small)
                    if fm_res.multi_face_landmarks:
                        last_looking_down, last_gaze_abn, last_gaze_lbl, l_px, r_px = face_analyzer.evaluate(
                            fm_res.multi_face_landmarks[0].landmark, w, h, flip_camera
                        )
                        last_iris_pts = (l_px, r_px)
                    else:
                        last_looking_down, last_gaze_abn, last_gaze_lbl, last_iris_pts = False, False, "", (None, None)
            else:
                last_looking_down, last_gaze_abn, last_gaze_lbl, last_iris_pts = False, False, "", (None, None)

            down_active = check_pitch_down and (last_looking_down or pose_down_flag)
            hands_active = check_hands_visibility and (num_people == 1) and (last_num_hands < 2)
            missing = (num_people == 0)

            phone_conf, phone_tau, _ = t_phone.update(len(phones) > 0, "PHONE_DETECTED", dt, stream_t, frame_cnt, frame, logger)
            hands_conf, hands_tau, _ = t_hands.update(hands_active, "HANDS_NOT_VISIBLE", dt, stream_t, frame_cnt, frame, logger)
            head_conf, head_tau, head_act = t_head.update(
                head_abn and not down_active, head_lbl, dt, stream_t, frame_cnt, frame, logger
            )
            pitch_conf, pitch_tau, _ = t_pitch.update(down_active, "LOOKING_DOWN", dt, stream_t, frame_cnt, frame, logger)
            gaze_conf, gaze_tau, gaze_act = t_gaze.update(last_gaze_abn, last_gaze_lbl, dt, stream_t, frame_cnt, frame, logger)
            abs_conf, abs_tau, _ = t_absent.update(missing, "CANDIDATE_MISSING", dt, stream_t, frame_cnt, frame, logger)
            mul_conf, mul_tau, _ = t_multi.update(num_people > 1, "MULTIPLE_PEOPLE_DETECTED", dt, stream_t, frame_cnt, frame, logger)

            alerts: list[str] = []
            if abs_conf:
                alerts.append(f"CANDIDATE MISSING ({abs_tau:.1f}s)")
            if mul_conf:
                alerts.append(f"MULTIPLE PEOPLE ({num_people})")
            if phone_conf:
                alerts.append(f"PHONE ({phone_tau:.1f}s)")
            if head_conf:
                alerts.append(f"{head_act} ({head_tau:.1f}s)")
            if pitch_conf:
                alerts.append(f"LOOKING_DOWN ({pitch_tau:.1f}s)")
            if gaze_conf:
                alerts.append(f"{gaze_act} ({gaze_tau:.1f}s)")
            if hands_conf:
                alerts.append(f"HANDS NOT VISIBLE ({hands_tau:.1f}s)")

            any_confirmed = any((abs_conf, mul_conf, phone_conf, head_conf, pitch_conf, gaze_conf, hands_conf))
            if record_frame_flags:
                frame_abnormal_flags.append(1 if any_confirmed else 0)

            need_vis = show_window or (save_evidence and any_confirmed)
            vis = render_annotated_frame(
                frame, w, h, valid_idxs, boxes, head_abn, last_looking_down, pose_down_flag,
                status_txt, last_hand_pts, last_iris_pts, last_gaze_abn, calcs, phones,
                alerts, stream_t, frame_cnt, fps_ema,
            ) if need_vis else None

            if save_evidence and vis is not None and any_confirmed:
                for tm in (t_phone, t_hands, t_head, t_pitch, t_gaze, t_absent, t_multi):
                    if tm.event_id is not None and tm.confirm_f == frame_cnt and tm.snap_cnt == 1:
                        prev_path = tm.first_snap_path
                        if prev_path and os.path.exists(prev_path):
                            os.remove(prev_path)
                            if logger.snapshots:
                                logger.snapshots.pop()
                        tm.first_snap_path = logger.save_periodic_snapshot(
                            tm.event_id, tm.label, 1, vis, f_idx=frame_cnt, t_sec=stream_t
                        )

            if show_window and vis is not None:
                cv2.imshow("Exam Proctoring", vis)
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    break
                if key == ord("c"):
                    head_analyzer.reset()
                    face_analyzer.reset()
                    wrist_stabilizer.tracks.clear()
                    hyst_pose_pitch.reset()
                    cal_pose_down.clear()
                    base_pose_down = None
                    pose_warmup_cnt = 0
    finally:
        for tm in (t_cam, t_phone, t_hands, t_head, t_pitch, t_gaze, t_absent, t_multi):
            tm.flush(logger, frame_cnt, stream_t)
        if async_dev:
            async_dev.close()
        mp_hands.close()
        mp_face_mesh.close()
        cap.release()
        if show_window:
            cv2.destroyAllWindows()

    avg_fps = (bench_frames / max(time.perf_counter() - bench_start, 1e-6)) if (bench_start and bench_frames) else 0.0
    return logger.events, avg_fps, frame_abnormal_flags


# ==============================================================================
# 7. WINDOW-BASED DATASET EVALUATION, CONFUSION MATRIX & VISUAL CHARTS
# ==============================================================================
def load_gt_csv_overrides(dataset_dir: str) -> dict[str, int]:
    """Optional ground_truth.csv in dataset_dir with columns: video,label (0/1 or normal/cheat)."""
    csv_path = os.path.join(dataset_dir, "ground_truth.csv")
    overrides: dict[str, int] = {}
    if not os.path.exists(csv_path):
        return overrides
    with open(csv_path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            v_key = (row.get("video") or row.get("file") or "").strip().lower().replace("\\", "/")
            raw_lbl = (row.get("label") or row.get("ground_truth") or "").strip().lower()
            if not v_key:
                continue
            if raw_lbl in ("0", "normal", "not_cheat", "non_cheat", "no_cheat", "honest"):
                overrides[v_key] = 0
            elif raw_lbl in ("1", "cheat", "abnormal", "suspicious"):
                overrides[v_key] = 1
    return overrides


def infer_gt(vpath: str, root: str, overrides: dict[str, int] | None = None) -> int | None:
    rel = os.path.relpath(vpath, root).lower().replace("\\", "/")
    fname = os.path.basename(vpath).lower()
    if overrides:
        if rel in overrides:
            return overrides[rel]
        if fname in overrides:
            return overrides[fname]

    norm = re.sub(r"[\s\-]+", "_", rel)
    if any(k in norm for k in ("not_cheat", "non_cheat", "no_cheat", "no_cheating", "normal", "honest", "clean")):
        return 0
    if any(k in norm for k in ("cheat", "cheating", "abnormal", "suspicious")):
        return 1
    return None


def compute_window_outcomes(
    frame_flags: list[int],
    gt: int,
    win_frames: int = EVAL_WINDOW_FRAMES,
    stride: int = EVAL_WINDOW_STRIDE,
    max_abn_clean: int = CLEAN_WINDOW_MAX_ABNORMAL,
) -> tuple[int, int, int, int, int]:
    """
    - For cheat videos (gt == 1): detected cheat windows count as TP; normal stretches
      inside the video do not count as FN because cheating does not occur across the
      entire video. (If zero windows in a cheat video trigger at all, 1 FN is recorded.)
    - For normal videos (gt == 0): clean windows count as TN; flagged windows count as FP.
    """
    if not frame_flags:
        return 0, 0, 0, 0, 0

    tp = fp = tn = fn = total_w = 0
    n = len(frame_flags)
    for start in range(0, n, stride):
        chunk = frame_flags[start:start + win_frames]
        if len(chunk) < max(5, win_frames // 2):
            continue
        total_w += 1
        abn_cnt = sum(chunk)
        win_pred = 1 if abn_cnt > max_abn_clean else 0
        if gt == 1:
            if win_pred == 1:
                tp += 1
        else:
            if win_pred == 1:
                fp += 1
            else:
                tn += 1

    if gt == 1 and total_w > 0 and tp == 0:
        fn = 1

    return tp, fp, tn, fn, total_w


def save_confusion_matrix_plot(tp: int, fp: int, tn: int, fn: int, out_path: str):
    cm = np.array([[tn, fp], [fn, tp]], dtype=np.int64)
    cell_tags = [["TN", "FP"], ["FN", "TP"]]
    total = max(int(cm.sum()), 1)

    fig, ax = plt.subplots(figsize=(6.4, 5.4), dpi=160)
    im = ax.imshow(cm, cmap="Blues", vmin=0, vmax=max(int(cm.max()), 1))
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Window Count", fontsize=10)

    classes = ["Clean / Normal (0)", "Cheat (1)"]
    ax.set_xticks([0, 1], labels=classes, fontsize=10, fontweight="bold")
    ax.set_yticks([0, 1], labels=classes, fontsize=10, fontweight="bold")
    ax.set_xlabel("Predicted Window", fontsize=11, fontweight="bold", labelpad=8)
    ax.set_ylabel("Actual (Ground Truth)", fontsize=11, fontweight="bold", labelpad=8)
    ax.set_title(f"Window Confusion Matrix (Windows = {int(cm.sum())})", fontsize=12, fontweight="bold", pad=12)

    thresh = cm.max() * 0.55 if cm.max() > 0 else 0.5
    for r in range(2):
        for c in range(2):
            val = int(cm[r, c])
            pct = (val / total) * 100.0
            color = "white" if val > thresh else "#111827"
            ax.text(
                c, r, f"{cell_tags[r][c]}\n{val} ({pct:.1f}%)",
                ha="center", va="center", color=color, fontsize=11, fontweight="bold",
            )

    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def save_metrics_bar_chart(metrics: dict[str, float], out_path: str):
    names = ["Accuracy", "Precision", "Recall", "F1-Score", "Specificity", "False Pos. Rate"]
    keys = ["acc", "prec", "rec", "f1", "spec", "fpr"]
    vals = [metrics[k] for k in keys]
    colors = ["#2563eb", "#0d9488", "#16a34a", "#7c3aed", "#0284c7", "#dc2626"]

    fig, ax = plt.subplots(figsize=(8.2, 5.0), dpi=160)
    bars = ax.bar(names, vals, color=colors, width=0.55, edgecolor="#1f2937", linewidth=0.7)

    ax.set_ylim(0, 112)
    ax.set_ylabel("Percentage (%)", fontsize=11, fontweight="bold")
    ax.set_title("Exam Proctoring Evaluation Metrics (Frame Windows)", fontsize=12, fontweight="bold", pad=12)
    ax.grid(axis="y", linestyle="--", alpha=0.45)
    ax.set_axisbelow(True)
    ax.tick_params(axis="x", labelsize=9.5)
    for lbl in ax.get_xticklabels():
        lbl.set_fontweight("bold")

    for bar, v in zip(bars, vals):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            v + 2.2,
            f"{v:.1f}%",
            ha="center", va="bottom", fontsize=9.5, fontweight="bold", color="#111827",
        )

    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def compute_metrics(tp: int, fp: int, tn: int, fn: int, labeled_windows: int) -> dict[str, float]:
    acc = ((tp + tn) / labeled_windows) * 100.0 if labeled_windows else 0.0
    prec = (tp / (tp + fp) * 100.0) if (tp + fp) else 0.0
    rec = (tp / (tp + fn) * 100.0) if (tp + fn) else 0.0
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) else 0.0
    spec = (tn / (tn + fp) * 100.0) if (tn + fp) else 0.0
    fpr = (fp / (fp + tn) * 100.0) if (fp + tn) else 0.0
    return {"acc": acc, "prec": prec, "rec": rec, "f1": f1, "spec": spec, "fpr": fpr}


def evaluate_dataset(
    dataset_dir: str,
    pose_model: YOLO,
    obj_model: YOLO,
    verifier: ClipDeviceVerifier,
    show_window: bool,
    check_hands_visibility: bool = True,
    check_pitch_down: bool = True,
    save_snapshots: bool = True,
):
    videos = sorted({p for ext in VIDEO_EXTS for p in glob.glob(os.path.join(dataset_dir, "**", ext), recursive=True)})
    if not videos:
        print(f"No videos found in '{dataset_dir}'.")
        return

    overrides = load_gt_csv_overrides(dataset_dir)
    tp = fp = tn = fn = labeled_windows = unlabeled = 0
    fps_list, rows = [], []
    behavior_counts: Counter[str] = Counter()

    for i, vp in enumerate(videos, 1):
        rel = os.path.relpath(vp, dataset_dir)
        events, fps, frame_flags = run_on_source(
            vp, pose_model, obj_model, verifier,
            show_window=show_window, flip_camera=False, save_evidence=save_snapshots,
            check_hands_visibility=check_hands_visibility, check_pitch_down=check_pitch_down,
            record_frame_flags=True,
        )
        if fps > 0:
            fps_list.append(fps)
        for ev in events:
            behavior_counts[ev["behavior"]] += 1

        gt = infer_gt(vp, dataset_dir, overrides)
        abn_frames = sum(frame_flags)
        v_tp = v_fp = v_tn = v_fn = v_w = 0
        if gt is not None:
            v_tp, v_fp, v_tn, v_fn, v_w = compute_window_outcomes(frame_flags, gt)
            tp += v_tp
            fp += v_fp
            tn += v_tn
            fn += v_fn
            labeled_windows += v_w
            w_summary = f"W={v_w}(TP:{v_tp},FP:{v_fp},TN:{v_tn},FN:{v_fn})"
        else:
            unlabeled += 1
            w_summary = f"N/A(abn_frames:{abn_frames}/{len(frame_flags)})"

        ev_summary = "; ".join(f"{e['behavior']}@{e['start_time']}-{e['end_time']}(f{e['start_frame']}-f{e['end_frame']})" for e in events) or "NONE"
        print(f"[{i}/{len(videos)}] {rel:26s} | GT:{str(gt) if gt is not None else 'N/A':3s} | {w_summary:26s} | FPS:{fps:4.1f} | {ev_summary}")
        rows.append([rel, gt if gt is not None else "N/A", v_w, v_tp, v_fp, v_tn, v_fn, len(events), ev_summary, f"{fps:.2f}"])

    if unlabeled > 0:
        print(f"\n[Note] {unlabeled} video(s) had GT=N/A (not matched as normal/cheat). Rename folders/files or add ground_truth.csv.")

    mean_fps = float(np.mean(fps_list)) if fps_list else 0.0
    mean_lat_ms = (1000.0 / mean_fps) if mean_fps > 0 else 0.0
    total_events = sum(behavior_counts.values())
    breakdown_str = "; ".join(f"{b}:{c}" for b, c in behavior_counts.most_common()) or "NONE"

    with open(EVAL_SUMMARY_CSV, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["video", "ground_truth", "windows", "tp", "fp", "tn", "fn", "event_count", "events", "avg_fps"])
        w.writerows(rows)
        if labeled_windows > 0:
            m = compute_metrics(tp, fp, tn, fn, labeled_windows)
            w.writerow([
                "CONFUSION_MATRIX",
                f"W={labeled_windows}",
                f"Actual_Cheat={tp + fn} Actual_Norm={tn + fp}",
                tp, fp, tn, fn,
                f"Pred_Cheat={tp + fp} Pred_Norm={tn + fn}",
                f"WinSize={EVAL_WINDOW_FRAMES}f",
                "",
            ])
            w.writerow([
                "METRICS_SUMMARY",
                f"W={labeled_windows}",
                f"TP={tp} FP={fp} TN={tn} FN={fn}",
                f"Acc={m['acc']:.2f}% Prec={m['prec']:.2f}% Rec={m['rec']:.2f}% F1={m['f1']:.2f}% Spec={m['spec']:.2f}% FPR={m['fpr']:.2f}%",
                "", "", "",
                total_events,
                f"Mean_Latency={mean_lat_ms:.1f}ms",
                f"{mean_fps:.2f}",
            ])
        w.writerow(["BEHAVIOR_BREAKDOWN", "", "", "", "", "", "", total_events, breakdown_str, ""])

    if labeled_windows > 0:
        m = compute_metrics(tp, fp, tn, fn, labeled_windows)
        save_confusion_matrix_plot(tp, fp, tn, fn, CONFUSION_MATRIX_PNG)
        save_metrics_bar_chart(m, METRICS_CHART_PNG)

        print(f"\n=== CONFUSION MATRIX (Window={EVAL_WINDOW_FRAMES} frames, Stride={EVAL_WINDOW_STRIDE} frames) ===")
        print("                  Pred Clean    Pred Cheat")
        print(f"  Actual Normal :    TN = {tn:4d}     FP = {fp:4d}")
        print(f"  Actual Cheat  :    FN = {fn:4d}     TP = {tp:4d}")

        print("\n=== DATASET EVALUATION METRICS ===")
        print(f"Evaluated Wins : {labeled_windows} (TP={tp}, FP={fp}, TN={tn}, FN={fn})")
        print(f"Accuracy       : {m['acc']:.2f}%")
        print(f"Precision      : {m['prec']:.2f}%")
        print(f"Recall (Sens.) : {m['rec']:.2f}%")
        print(f"F1-Score       : {m['f1']:.2f}%")
        print(f"Specificity    : {m['spec']:.2f}%")
        print(f"False Pos. Rate: {m['fpr']:.2f}%")
        print(f"Saved CM chart : {CONFUSION_MATRIX_PNG}")
        print(f"Saved bar chart: {METRICS_CHART_PNG}")

    print("\n=== PER-BEHAVIOR EVENT BREAKDOWN ===")
    if behavior_counts:
        for beh, cnt in behavior_counts.most_common():
            pct = (cnt / total_events * 100.0) if total_events else 0.0
            print(f"  - {beh:24s}: {cnt:3d} ({pct:5.1f}%)")
    else:
        print("  No abnormal events triggered.")

    if save_snapshots:
        print(f"\nSaved Snapshots: {SNAPSHOT_DIR}/ (index: {SNAPSHOTS_CSV})")
    if fps_list:
        print(f"\nMean CPU FPS   : {mean_fps:.1f} FPS ({mean_lat_ms:.1f} ms/frame)")
    print(f"Saved report     : {EVAL_SUMMARY_CSV}")


def main():
    p = argparse.ArgumentParser(description="Optimized GPU-Free Exam Proctoring")
    p.add_argument("--dataset", type=str, default=None)
    p.add_argument("--video", type=str, default=None)
    p.add_argument("--show", action="store_true")
    p.add_argument("--ignore-hands", action="store_true", help="Skip HANDS_NOT_VISIBLE during dataset evaluation")
    p.add_argument("--ignore-pitch", action="store_true", help="Skip LOOKING_DOWN during dataset evaluation")
    p.add_argument("--no-snapshots", action="store_true", help="Disable saving snapshots during dataset evaluation")
    args = p.parse_args()

    pose_model = YOLO(ensure_openvino(POSE_PT_PATH, POSE_IMG_SIZE), task="pose")
    obj_model = load_phone_model()
    verifier = ClipDeviceVerifier()

    if args.dataset:
        evaluate_dataset(
            args.dataset, pose_model, obj_model, verifier,
            show_window=args.show,
            check_hands_visibility=(not args.ignore_hands),
            check_pitch_down=(not args.ignore_pitch),
            save_snapshots=(not args.no_snapshots),
        )
    else:
        is_live_feed = args.video is None
        src = args.video if args.video else VIDEO_SOURCE
        events, fps, _ = run_on_source(
            src, pose_model, obj_model, verifier,
            show_window=True, flip_camera=(is_live_feed and FLIP_CAMERA),
            save_evidence=False,
        )
        print(f"\nEvents logged ({len(events)}):")
        for e in events:
            print(f"  - {e['behavior']:24s} | {e['start_time']}->{e['end_time']} (f{e['start_frame']}-f{e['end_frame']}) | {e['duration_sec']:.2f}s")
        if fps > 0:
            print(f"Mean CPU FPS: {fps:.1f} ({1000.0 / fps:.1f} ms/frame)")


if __name__ == "__main__":
    main()