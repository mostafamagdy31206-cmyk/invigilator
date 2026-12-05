"""
GPU-Free Exam Invigilation System  -  single-file version
YOLOv8n-Pose (CPU) + angle geometry + dynamic threshold + hysteresis + dwell-time rule.

Run:   py invigilator_single.py --source 0 --show          (webcam, press q to quit)
       py invigilator_single.py --source test.mp4 --show   (video file)
Needs: pip install ultralytics opencv-python numpy openpyxl
Output: runs/exam/events.csv, events.xlsx, snapshots/
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import threading
import time
from collections import Counter, deque
from dataclasses import asdict, dataclass
from datetime import datetime
from enum import Enum
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np


# ==============================================================================
# PART 0 - Configuration
# ==============================================================================
@dataclass
class Config:
    # --- 1.1 detection -------------------------------------------------
    weights: str = "yolov8n-pose.pt"   # used as released, no fine-tuning
    imgsz: int = 640
    det_conf: float = 0.40
    nms_iou: float = 0.70              # IoU used by NMS inside Ultralytics
    device: str = "cpu"
    tracker: str = "bytetrack.yaml"    # persistent student IDs

    # --- 1.1 landmark gate (Table 1) ----------------------------------
    c_min: float = 0.50                # min confidence for a face landmark
    shoulder_c_min: float = 0.50
    eps: float = 1e-6                  # min vector norm for a valid angle
    backward_with_ears: bool = True    # nose+eyes missing, shoulders visible => backward
                                       # (set False if looking DOWN gets flagged as backward)

    # --- looking down vs backward (heuristics, tune on your camera) -------
    down_nose_conf: float = 0.20       # nose still weakly seen => head bowed, not turned away
    down_ratio: float = 0.85           # ear-to-shoulder drop below 85% of own baseline => bowed
    flag_looking_down: bool = False    # False: looking down is treated as normal (writing)

    # --- 2.3 dynamic threshold (eq. 9) ---------------------------------
    theta0_eye: float = 60.0           # base threshold, eye triangle
    theta0_ear: float = 60.0           # MUST be calibrated (ear angles differ)
    alpha: float = 0.0                 # deg / metre   (fit with calibration.py)
    beta: float = 0.0                  # deg / deg     (fit with calibration.py)
    offset_min: float = -15.0          # clip: threshold in [base+min, base+max]
    offset_max: float = 25.0
    backward_value: float = 179.0      # pseudo-angle fed in when "turned away"
    pos_ema: float = 0.2               # slow EMA on the seat position

    # --- 2.4.1 smoothing -----------------------------------------------
    median_window: int = 5
    ema_rho: float = 0.5

    # --- 2.4.5 hysteresis + dwell time ---------------------------------
    hyst_band_h: float = 4.0           # degrees (calibrate on honest data)
    gap_frames_g: int = 2              # frames below lower threshold to end
    tau_crit: float = 1.5              # seconds (calibrate: > p99 innocent)
    max_dt: float = 1.0                # a stall longer than this adds no dwell
    lost_timeout_s: float = 2.0        # undetermined this long -> close episode

    # --- 2.2.3/2.2.4 label ---------------------------------------------
    asym_min_deg: float = 3.0          # |delta theta| needed to cast a vote
    flip_lr: bool = False              # swap left/right wording

    # --- 1.3 evidence --------------------------------------------------
    output_dir: str = "runs/exam"
    snapshot_interval_s: float = 2.0
    homography_path: Optional[str] = None

    @classmethod
    def load(cls, path: str) -> "Config":
        with open(path) as f:
            return cls(**json.load(f))

    def save(self, path: str) -> None:
        with open(path, "w") as f:
            json.dump(asdict(self), f, indent=2)


# ==============================================================================
# PART 1 - Vector geometry (eq. 1-8)
# ==============================================================================
def dist(x, y) -> float:                         # eq. (1)
    return float(np.linalg.norm(np.asarray(x, float) - np.asarray(y, float)))


def cross2(u, w) -> float:
    """2-D cross product u1*w2 - u2*w1."""
    return float(u[0] * w[1] - u[1] * w[0])


def interior_angle_deg(v0, v1, v2, eps: float = 1e-6) -> Optional[float]:
    """Interior angle at v0 of triangle (v0, v1, v2), in degrees.

    Uses atan2(|u x w|, u.w)  (eq. 6) instead of arccos - same value but
    well-conditioned near 0 and 180 degrees. Returns None if a side is < eps.
    """
    v0, v1, v2 = (np.asarray(v, float) for v in (v0, v1, v2))
    u, w = v1 - v0, v2 - v0
    if np.linalg.norm(u) < eps or np.linalg.norm(w) < eps:
        return None
    return math.degrees(math.atan2(abs(cross2(u, w)), float(np.dot(u, w))))


def interior_angle_arccos_deg(v0, v1, v2) -> float:
    """Reference law-of-cosines version (eq. 3), kept for tests only."""
    v0, v1, v2 = (np.asarray(v, float) for v in (v0, v1, v2))
    u, w = v1 - v0, v2 - v0
    c = np.dot(u, w) / (np.linalg.norm(u) * np.linalg.norm(w))
    return math.degrees(math.acos(float(np.clip(c, -1.0, 1.0))))


def pair_angles(nose, left, right, eps: float = 1e-6) -> Optional[Tuple[float, float]]:
    """(theta_a, theta_b): angles at `left` and `right` vertices (eq. 4 / 5).

    Pass eyes -> (theta1, theta2); pass ears -> (theta3, theta4).
    """
    a = interior_angle_deg(left, nose, right, eps)
    b = interior_angle_deg(right, nose, left, eps)
    if a is None or b is None:
        return None
    return a, b


def asymmetry(theta_a: float, theta_b: float) -> float:   # eq. (7)
    return theta_a - theta_b


def yaw_projection(nose, left, right, eps: float = 1e-6) -> Optional[float]:
    """Signed lateral offset of the nose from the eye (or ear) midpoint,
    measured along the interocular axis and expressed in interocular lengths.

    > 0  : nose displaced toward `right` keypoint (subject's right)
    < 0  : nose displaced toward `left`  keypoint (subject's left)
    ~ 0  : facing the camera

    Roll and translation invariant (axis rotates with the head). This is the
    *dot-product* form of the signed projection of eq. (8); see README note on
    why the cross-product form cannot encode yaw direction.
    """
    nose, left, right = (np.asarray(v, float) for v in (nose, left, right))
    axis = right - left
    L = float(np.linalg.norm(axis))
    if L < eps:
        return None
    mid = 0.5 * (left + right)
    return float(np.dot(nose - mid, axis) / (L * L))


# ==============================================================================
# PART 2 - Landmark confidence gate (Table 1)
# ==============================================================================
# COCO keypoint indices kept from the 17 predicted
NOSE, EYE_L, EYE_R, EAR_L, EAR_R, SH_L, SH_R = range(7)


class FaceState(Enum):
    EYES = "eyes"                # both eyes (+nose) valid  -> eye triangle
    EARS = "ears"                # eyes invalid, ears valid -> ear triangle
    TURNED_AWAY = "turned_away"  # no face point, shoulders visible -> backward
    LOST = "lost"                # occluded / detection lost -> undetermined
    DOWN = "looking_down"        # head bowed (set by StudentMonitor, not the gate)


@dataclass
class GateResult:
    state: FaceState
    nose: Optional[np.ndarray] = None
    left: Optional[np.ndarray] = None      # left eye or left ear
    right: Optional[np.ndarray] = None     # right eye or right ear
    shoulder_mid: Optional[np.ndarray] = None


def gate_landmarks(xy: np.ndarray, conf: np.ndarray,
                   c_min: float, shoulder_c_min: float,
                   backward_with_ears: bool = True) -> GateResult:
    """xy: (>=7, 2) pixels, conf: (>=7,) confidences."""
    ok = conf[:5] >= c_min
    sh_ok = bool(conf[SH_L] >= shoulder_c_min and conf[SH_R] >= shoulder_c_min)
    sh_mid = 0.5 * (xy[SH_L] + xy[SH_R]) if sh_ok else None

    if ok[NOSE] and ok[EYE_L] and ok[EYE_R]:
        return GateResult(FaceState.EYES, xy[NOSE], xy[EYE_L], xy[EYE_R], sh_mid)
    if ok[NOSE] and ok[EAR_L] and ok[EAR_R]:
        return GateResult(FaceState.EARS, xy[NOSE], xy[EAR_L], xy[EAR_R], sh_mid)
    # Table 1, third row. Looking backward typically leaves the EARS detected
    # while nose and eyes vanish; no triangle can be built, so shoulders decide.
    # backward_with_ears=False restores the stricter rule (all 5 points missing).
    front_visible = bool(ok[NOSE] or ok[EYE_L] or ok[EYE_R])
    nothing_visible = not ok.any()
    if nothing_visible or (backward_with_ears and not front_visible):
        state = FaceState.TURNED_AWAY if sh_ok else FaceState.LOST
        return GateResult(state, shoulder_mid=sh_mid)
    # Some face points visible but no usable triangle (e.g. nose hidden):
    # treat as undetermined rather than risk a false "looking backward".
    return GateResult(FaceState.LOST, shoulder_mid=sh_mid)


# ==============================================================================
# PART 3 - Floor mapping / homography (eq. 11-13)
# ==============================================================================
def _normalise(pts: np.ndarray):
    """Hartley normalisation: zero mean, mean distance sqrt(2)."""
    c = pts.mean(axis=0)
    s = np.sqrt(2) / max(np.mean(np.linalg.norm(pts - c, axis=1)), 1e-12)
    T = np.array([[s, 0, -s * c[0]], [0, s, -s * c[1]], [0, 0, 1]])
    return (pts - c) * s, T


def estimate_homography(img_pts: Sequence, floor_pts: Sequence) -> np.ndarray:
    """Direct Linear Transform, eq. (12). Needs N >= 4 points, none 3 collinear.
    h = right singular vector of A with the smallest singular value."""
    P = np.asarray(img_pts, float)
    Q = np.asarray(floor_pts, float)
    if len(P) < 4 or len(P) != len(Q):
        raise ValueError("need >= 4 matching point pairs")
    Pn, Tp = _normalise(P)
    Qn, Tq = _normalise(Q)
    rows = []
    for (x, y), (u, v) in zip(Pn, Qn):
        rows.append([-x, -y, -1, 0, 0, 0, u * x, u * y, u])
        rows.append([0, 0, 0, -x, -y, -1, v * x, v * y, v])
    A = np.asarray(rows)                          # (2N, 9)
    _, _, Vt = np.linalg.svd(A)
    Hn = Vt[-1].reshape(3, 3)
    H = np.linalg.inv(Tq) @ Hn @ Tp               # undo normalisation
    return H / H[2, 2]


def apply_homography(H: np.ndarray, pt) -> np.ndarray:   # eq. (11)
    v = H @ np.array([pt[0], pt[1], 1.0])
    return v[:2] / v[2]


class FloorMapper:
    """Image point -> floor metres, plus camera position and row direction."""

    def __init__(self, H, camera_floor, row_dir=(1.0, 0.0),
                 seats: Optional[Dict[str, Sequence[float]]] = None):
        self.H = np.asarray(H, float)
        self.camera = np.asarray(camera_floor, float)
        r = np.asarray(row_dir, float)
        self.row_dir = r / np.linalg.norm(r)       # eq. (13), global row direction
        self.seats = {k: np.asarray(v, float) for k, v in (seats or {}).items()}

    def to_floor(self, img_pt) -> np.ndarray:
        return apply_homography(self.H, img_pt)

    def nearest_seat(self, floor_pt, radius: float = 0.6) -> Optional[str]:
        best, bd = None, radius
        for name, p in self.seats.items():
            d = float(np.linalg.norm(p - floor_pt))
            if d <= bd:
                best, bd = name, d
        return best

    def save(self, path: str) -> None:
        with open(path, "w") as f:
            json.dump({"H": self.H.tolist(), "camera_floor": self.camera.tolist(),
                       "row_dir": self.row_dir.tolist(),
                       "seats": {k: v.tolist() for k, v in self.seats.items()}}, f, indent=2)

    @classmethod
    def load(cls, path: str) -> "FloorMapper":
        with open(path) as f:
            d = json.load(f)
        return cls(d["H"], d["camera_floor"], d.get("row_dir", (1, 0)), d.get("seats"))


# ==============================================================================
# PART 4 - Dynamic threshold (eq. 9, 10, 14)
# ==============================================================================
def row_alignment_deg(row_dir: np.ndarray, p: np.ndarray, c: np.ndarray) -> float:
    """psi_i = arccos(|r_i . s_i|), eq. (10)."""
    v = p - c
    n = np.linalg.norm(v)
    if n < 1e-9:
        return 0.0
    s = v / n
    return math.degrees(math.acos(float(np.clip(abs(np.dot(row_dir, s)), 0.0, 1.0))))


def dynamic_threshold(cfg: Config, base: float, pos: Optional[np.ndarray],
                      camera: Optional[np.ndarray], row_dir: Optional[np.ndarray]) -> float:
    """Theta_i = base + alpha*||p-c|| + beta*psi, clipped to a calibrated band (eq. 9)."""
    th = base
    if pos is not None and camera is not None and row_dir is not None:
        d = float(np.linalg.norm(pos - camera))
        psi = row_alignment_deg(row_dir, pos, camera)
        th = base + cfg.alpha * d + cfg.beta * psi
    return float(np.clip(th, base + cfg.offset_min, min(base + cfg.offset_max, 178.0)))


def fit_alpha_beta(theta0: float, y: np.ndarray, d: np.ndarray, psi: np.ndarray
                   ) -> Tuple[float, float, int]:
    """Least squares, eq. (14): gamma = argmin ||y - theta0*1 - X gamma||^2.

    Returns (alpha, beta, rank). rank < 2 means distance and row-angle vary
    together, so alpha and beta cannot be separated.
    """
    X = np.column_stack([d, psi])
    rank = int(np.linalg.matrix_rank(X))
    gamma, *_ = np.linalg.lstsq(X, y - theta0, rcond=None)   # min-norm if rank-deficient
    return float(gamma[0]), float(gamma[1]), rank


# ==============================================================================
# PART 5 - Temporal smoothing (section 2.4.1)
# ==============================================================================
class AngleSmoother:
    def __init__(self, window: int = 5, rho: float = 0.5):
        self.buf = deque(maxlen=window)
        self.rho = rho
        self.value: Optional[float] = None

    def update(self, x: float) -> float:
        self.buf.append(x)
        med = float(np.median(self.buf))
        self.value = med if self.value is None else self.rho * med + (1 - self.rho) * self.value
        return self.value


# ==============================================================================
# PART 6 - Hysteresis + dwell-time decision rule (eq. 15-21)
# ==============================================================================
@dataclass
class DwellTransition:
    kind: str                 # "confirmed" | "ended"
    start_t: float            # time the over-threshold episode began
    t: float                  # time of this transition
    duration: float = 0.0     # filled on "ended"


class HysteresisDwell:
    """Schmitt trigger on the smoothed angle followed by a reset-on-drop timer.

    update(t, theta_hat, theta_i):
      theta_hat : smoothed angle, or None if undetermined (state is held)
      theta_i   : this student's dynamic threshold Theta_i(t)
    """

    def __init__(self, band_h: float, gap_g: int, tau_crit: float,
                 max_dt: float = 1.0, lost_timeout: float = 2.0):
        self.h, self.g = band_h, gap_g
        self.tau_crit, self.max_dt, self.lost_timeout = tau_crit, max_dt, lost_timeout
        self.reset()

    def reset(self) -> None:
        self.indicator = 0
        self.c = 0                      # consecutive frames below lower threshold
        self.tau = 0.0                  # uninterrupted dwell time, eq. (19)
        self.episode_start: Optional[float] = None
        self.confirmed = False
        self.last_t: Optional[float] = None
        self.last_valid_t: Optional[float] = None

    def update(self, t: float, theta_hat: Optional[float], theta_i: float
               ) -> Optional[DwellTransition]:
        dt = 0.0 if self.last_t is None else min(max(t - self.last_t, 0.0), self.max_dt)
        self.last_t = t

        # ---- undetermined frame: hold state, give up after a timeout ----
        if theta_hat is None:
            if (self.indicator and self.last_valid_t is not None
                    and t - self.last_valid_t > self.lost_timeout):
                return self._end(t)
            return None
        self.last_valid_t = t

        upper, lower = theta_i + self.h / 2, theta_i - self.h / 2     # eq. (20)
        self.c = self.c + 1 if theta_hat < lower else 0
        if theta_hat >= upper:                                         # eq. (21)
            self.indicator = 1
        elif self.c >= self.g:
            self.indicator = 0

        if self.indicator:
            if self.episode_start is None:
                self.episode_start = t
            self.tau += dt                                                 # eq. (19)
            if not self.confirmed and self.tau >= self.tau_crit:       # eq. (17)
                self.confirmed = True
                return DwellTransition("confirmed", self.episode_start, t)
            return None
        return self._end(t)

    def _end(self, t: float) -> Optional[DwellTransition]:
        out = None
        if self.confirmed and self.episode_start is not None:
            out = DwellTransition("ended", self.episode_start, t, t - self.episode_start)
        self.indicator, self.c, self.tau = 0, 0, 0.0                   # eq. (18) reset
        self.episode_start, self.confirmed = None, False
        return out


# ==============================================================================
# PART 7 - YOLOv8n-Pose detection + tracking
# ==============================================================================
@dataclass
class Person:
    track_id: int
    box: np.ndarray        # x1, y1, x2, y2
    xy: np.ndarray         # (7, 2): nose, eyes, ears, shoulders
    conf: np.ndarray       # (7,)
    score: float


class PoseTracker:
    """One forward pass -> boxes + 17 keypoints per person + persistent IDs.
    Only COCO indices 0-6 (face + shoulders) are kept."""

    def __init__(self, cfg: Config):
        from ultralytics import YOLO          # lazy import: tests don't need it
        self.cfg = cfg
        self.model = YOLO(cfg.weights)        # pre-trained, no fine-tuning

    def __call__(self, frame: np.ndarray) -> List[Person]:
        c = self.cfg
        res = self.model.track(frame, persist=True, imgsz=c.imgsz, conf=c.det_conf,
                               iou=c.nms_iou, device=c.device, tracker=c.tracker,
                               classes=[0], verbose=False)[0]
        if res.boxes is None or res.keypoints is None or len(res.boxes) == 0:
            return []
        n = len(res.boxes)
        ids = res.boxes.id
        if ids is None:                       # tracker has not assigned IDs yet
            return []
        ids = ids.int().cpu().numpy()
        boxes = res.boxes.xyxy.cpu().numpy()
        scores = res.boxes.conf.cpu().numpy()
        kxy = res.keypoints.xy.cpu().numpy()[:, :7, :]
        kc = res.keypoints.conf
        kc = kc.cpu().numpy()[:, :7] if kc is not None else np.ones((n, 7))
        return [Person(int(ids[i]), boxes[i], kxy[i], kc[i], float(scores[i])) for i in range(n)]


# ==============================================================================
# PART 8 - Per-student state machine
# ==============================================================================
@dataclass
class StudentEvent:
    kind: str                # "confirmed" | "ended"
    track_id: int
    seat_id: str
    behaviour: str           # left | right | backward | unspecified
    start_t: float
    t: float
    duration: float
    theta: float
    threshold: float


class StudentMonitor:
    def __init__(self, track_id: int, cfg: Config, mapper: Optional[FloorMapper]):
        self.id, self.cfg, self.mapper = track_id, cfg, mapper
        self.sm: Dict[int, AngleSmoother] = {
            j: AngleSmoother(cfg.median_window, cfg.ema_rho) for j in (1, 2, 3, 4)}
        self.dwell = HysteresisDwell(cfg.hyst_band_h, cfg.gap_frames_g, cfg.tau_crit,
                                     cfg.max_dt, cfg.lost_timeout_s)
        self.pos: Optional[np.ndarray] = None
        self.votes: Counter = Counter()
        self.episode_label = "unspecified"
        self.seat_id = f"T{track_id}"
        self.last_seen = 0.0
        # last values, used for snapshots / overlay
        self.theta_hat: Optional[float] = None
        self.threshold: float = cfg.theta0_eye
        self.state = FaceState.LOST
        self.gate = None
        self.tau = 0.0
        self.base_drop = deque(maxlen=150)     # ear-to-shoulder drop while facing the camera
        self.drop_ratio: Optional[float] = None  # current drop / own baseline (debug)

    # -- helpers --------------------------------------------------------
    def _update_position(self, shoulder_mid) -> None:
        if self.mapper is None or shoulder_mid is None:
            return
        p = self.mapper.to_floor(shoulder_mid)
        self.pos = p if self.pos is None else \
            (1 - self.cfg.pos_ema) * self.pos + self.cfg.pos_ema * p
        seat = self.mapper.nearest_seat(self.pos)
        if seat:
            self.seat_id = seat

    def _ear_drop(self, person: Person) -> Optional[float]:
        """(shoulder line - ear line) / shoulder width. Shrinks when the head bows."""
        c, xy, cfg = person.conf, person.xy, self.cfg
        if min(c[EAR_L], c[EAR_R]) < cfg.c_min or min(c[SH_L], c[SH_R]) < cfg.shoulder_c_min:
            return None
        width = float(np.linalg.norm(xy[SH_L] - xy[SH_R]))
        if width < 1e-6:
            return None
        return float((0.5 * (xy[SH_L][1] + xy[SH_R][1]) - 0.5 * (xy[EAR_L][1] + xy[EAR_R][1])) / width)

    def _classify_turned_away(self, person: Person) -> FaceState:
        """Face points gone, shoulders visible: backward, or just looking down?"""
        cfg = self.cfg
        if float(person.conf[NOSE]) >= cfg.down_nose_conf:
            return FaceState.DOWN                      # nose weakly visible -> head bowed
        r = self._ear_drop(person)
        if r is not None and len(self.base_drop) >= 20:
            base = float(np.median(self.base_drop))
            self.drop_ratio = r / base if base > 1e-6 else None
            if self.drop_ratio is not None and self.drop_ratio < cfg.down_ratio:
                return FaceState.DOWN                  # head sank toward shoulders
        return FaceState.TURNED_AWAY

    def _label(self, direction_sign: int) -> str:
        names = ("left", "right") if not self.cfg.flip_lr else ("right", "left")
        return names[1] if direction_sign > 0 else names[0]

    # -- main -----------------------------------------------------------
    def update(self, person: Person, t: float) -> Optional[StudentEvent]:
        cfg = self.cfg
        self.last_seen = t
        gate = gate_landmarks(person.xy, person.conf, cfg.c_min, cfg.shoulder_c_min,
                              cfg.backward_with_ears)
        self.state = gate.state
        self.gate = gate
        self.drop_ratio = None
        if gate.state is FaceState.EYES:                       # learn this student's normal posture
            r0 = self._ear_drop(person)
            if r0 is not None:
                self.base_drop.append(r0)
        elif gate.state is FaceState.TURNED_AWAY:
            self.state = self._classify_turned_away(person)
        self._update_position(gate.shoulder_mid)
        cam = self.mapper.camera if self.mapper else None
        row = self.mapper.row_dir if self.mapper else None

        theta_hat: Optional[float] = None
        base = cfg.theta0_eye

        if gate.state in (FaceState.EYES, FaceState.EARS):
            eyes = gate.state is FaceState.EYES
            base = cfg.theta0_eye if eyes else cfg.theta0_ear
            ang = pair_angles(gate.nose, gate.left, gate.right, cfg.eps)
            if ang is not None:
                ja, jb = (1, 2) if eyes else (3, 4)
                ta, tb = self.sm[ja].update(ang[0]), self.sm[jb].update(ang[1])
                theta_hat = max(ta, tb)                         # eq. (15)
                proj = yaw_projection(gate.nose, gate.left, gate.right, cfg.eps)
                d_theta = asymmetry(ta, tb)
                # direction from signed projection, confirmed by asymmetry:
                # nose toward `right` (proj>0) makes the angle at `right` larger,
                # so d_theta = ta - tb must be negative.
                if (proj is not None and abs(d_theta) >= cfg.asym_min_deg
                        and np.sign(proj) == -np.sign(d_theta)):
                    self.votes[self._label(int(np.sign(proj)))] += 1
        elif self.state is FaceState.TURNED_AWAY:
            theta_hat = cfg.backward_value                      # shoulders visible
            self.votes["backward"] += 1
        elif self.state is FaceState.DOWN:
            if cfg.flag_looking_down:
                theta_hat = cfg.backward_value
                self.votes["down"] += 1
            else:
                theta_hat = 0.0                                 # normal behaviour (writing)
        # FaceState.LOST -> theta_hat stays None (state held)

        self.threshold = dynamic_threshold(cfg, base, self.pos, cam, row)
        self.theta_hat = theta_hat
        tr = self.dwell.update(t, theta_hat, self.threshold)
        self.tau = self.dwell.tau

        if not self.dwell.indicator and not self.dwell.confirmed:
            self.votes.clear()
        if tr is None:
            return None
        if self.votes:
            self.episode_label = self.votes.most_common(1)[0][0]
        behaviour = self.episode_label
        if tr.kind == "ended":
            self.votes.clear()
            self.episode_label = "unspecified"
        return StudentEvent(tr.kind, self.id, self.seat_id, behaviour, tr.start_t, tr.t,
                            tr.duration, float(theta_hat if theta_hat is not None else 0.0),
                            self.threshold)


# ==============================================================================
# PART 9 - Evidence logging (CSV + snapshots)
# ==============================================================================
class EvidenceLogger:
    FIELDS = ["event_id", "status", "seat_id", "track_id", "behaviour",
              "start_time", "duration_s", "snapshots"]

    def __init__(self, out_dir: str):
        self.dir = out_dir
        self.snap_dir = os.path.join(out_dir, "snapshots")
        os.makedirs(self.snap_dir, exist_ok=True)
        self.csv_path = os.path.join(out_dir, "events.csv")
        self._lock = threading.Lock()
        self._open: Dict[int, dict] = {}
        self._next_id = 1
        if not os.path.exists(self.csv_path):
            with open(self.csv_path, "w", newline="") as f:
                csv.DictWriter(f, self.FIELDS).writeheader()
        else:                                    # resume numbering after restart
            with open(self.csv_path, newline="") as f:
                ids = [int(r["event_id"]) for r in csv.DictReader(f)]
            self._next_id = (max(ids) + 1) if ids else 1

    # rows are only ever appended; the LAST row per event_id is its current state
    def _append(self, rec: dict) -> None:
        row = dict(rec, snapshots=";".join(rec["snapshots"]))
        with self._lock, open(self.csv_path, "a", newline="") as f:
            csv.DictWriter(f, self.FIELDS).writerow(row)
            f.flush()
            os.fsync(f.fileno())

    def open_event(self, ev: StudentEvent, wall_start: float) -> int:
        eid = self._next_id
        self._next_id += 1
        rec = dict(event_id=eid, status="open", seat_id=ev.seat_id, track_id=ev.track_id,
                   behaviour=ev.behaviour,
                   start_time=datetime.fromtimestamp(wall_start).isoformat(timespec="seconds"),
                   duration_s=0.0, snapshots=[])
        self._open[ev.track_id] = rec
        self._append(rec)
        return eid

    def add_snapshot(self, track_id: int, path: str) -> None:
        rec = self._open.get(track_id)
        if rec:
            rec["snapshots"].append(os.path.relpath(path, self.dir))
            self._append(rec)

    def close_event(self, ev: StudentEvent) -> None:
        rec = self._open.pop(ev.track_id, None)
        if rec:
            rec["status"] = "closed"
            if ev.behaviour != "unspecified":
                rec["behaviour"] = ev.behaviour
            rec["duration_s"] = round(ev.duration, 2)
            self._append(rec)

    def snapshot_path(self, event_id: int, k: int) -> str:
        return os.path.join(self.snap_dir, f"event{event_id:05d}_{k:02d}.jpg")

    def n_snapshots(self, track_id: int) -> int:
        rec = self._open.get(track_id)
        return len(rec["snapshots"]) if rec else 0

    def event_id_of(self, track_id: int) -> int:
        return self._open[track_id]["event_id"]


def draw_overlay(frame: np.ndarray, person: Person, text: str,
                 color=(0, 0, 255)) -> np.ndarray:
    img = frame.copy()
    x1, y1, x2, y2 = person.box.astype(int)
    cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
    for (x, y), c in zip(person.xy, person.conf):
        if c > 0.3:
            cv2.circle(img, (int(x), int(y)), 3, (0, 255, 0), -1)
    cv2.putText(img, text, (x1, max(15, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)
    return img


def save_snapshot(frame: np.ndarray, person: Person, text: str, path: str) -> None:
    cv2.imwrite(path, draw_overlay(frame, person, text), [cv2.IMWRITE_JPEG_QUALITY, 85])


# ==============================================================================
# PART 10 - Excel regeneration + optional Google Drive upload
# ==============================================================================
def build_excel(csv_path: str, xlsx_path: str) -> None:
    from openpyxl import Workbook
    latest: Dict[str, dict] = {}
    with open(csv_path, newline="") as f:
        for r in csv.DictReader(f):
            latest[r["event_id"]] = r                # last row per event wins
    wb = Workbook()
    ws = wb.active
    ws.title = "events"
    ws.append(["Event ID", "Seat", "Behaviour", "Start", "Duration (s)", "Status", "Snapshots"])
    for r in sorted(latest.values(), key=lambda r: int(r["event_id"])):
        ws.append([int(r["event_id"]), r["seat_id"], r["behaviour"], r["start_time"],
                   float(r["duration_s"]), r["status"], r["snapshots"]])
    tmp = xlsx_path + ".tmp"
    wb.save(tmp)
    os.replace(tmp, xlsx_path)                       # atomic swap


class DriveUploader:
    def __init__(self, creds_json: str, folder_id: str, state_path: str):
        from google.oauth2 import service_account
        from googleapiclient.discovery import build
        creds = service_account.Credentials.from_service_account_file(
            creds_json, scopes=["https://www.googleapis.com/auth/drive.file"])
        self.svc = build("drive", "v3", credentials=creds, cache_discovery=False)
        self.folder = folder_id
        self.state_path = state_path
        self.ids: Dict[str, str] = json.load(open(state_path)) if os.path.exists(state_path) else {}

    def upload(self, path: str, key: str) -> None:
        from googleapiclient.http import MediaFileUpload
        media = MediaFileUpload(path, resumable=True)
        if key in self.ids:                                   # update in place (Excel)
            self.svc.files().update(fileId=self.ids[key], media_body=media).execute()
        else:
            meta = {"name": os.path.basename(path), "parents": [self.folder]}
            self.ids[key] = self.svc.files().create(body=meta, media_body=media,
                                                    fields="id").execute()["id"]
        json.dump(self.ids, open(self.state_path, "w"))

    def has(self, key: str) -> bool:
        return key in self.ids


class SyncWorker(threading.Thread):
    def __init__(self, out_dir: str, uploader: Optional[DriveUploader] = None,
                 period_s: float = 20.0):
        super().__init__(daemon=True)
        self.out_dir, self.up, self.period = out_dir, uploader, period_s
        self.stop_flag = threading.Event()

    def run(self) -> None:
        backoff = self.period
        while not self.stop_flag.is_set():
            try:
                self.sync_once()
                backoff = self.period
            except Exception as e:                       # network drop etc. -> retry later
                print(f"[sync] {e!r}; retrying in {backoff:.0f}s")
                backoff = min(backoff * 2, 600)
            self.stop_flag.wait(backoff)

    def sync_once(self) -> None:
        csv_path = os.path.join(self.out_dir, "events.csv")
        xlsx = os.path.join(self.out_dir, "events.xlsx")
        if not os.path.exists(csv_path):
            return
        build_excel(csv_path, xlsx)
        if self.up is None:
            return
        snaps = os.path.join(self.out_dir, "snapshots")
        for name in sorted(os.listdir(snaps)):
            if not self.up.has(name):
                self.up.upload(os.path.join(snaps, name), name)
        self.up.upload(xlsx, "events.xlsx")

    def stop(self) -> None:
        self.stop_flag.set()
        try:
            self.sync_once()
        except Exception:
            pass


# ==============================================================================
# PART 11 - Pipeline (camera frame -> events) + live drawing
# ==============================================================================
class InvigilationPipeline:
    FORGET_AFTER_S = 30.0       # drop monitors of tracks not seen for this long

    def __init__(self, cfg: Config, detector=None, logger: Optional[EvidenceLogger] = None):
        self.cfg = cfg
        self.detector = detector or PoseTracker(cfg)
        self.logger = logger or EvidenceLogger(cfg.output_dir)
        self.mapper = FloorMapper.load(cfg.homography_path) if cfg.homography_path else None
        self.students: Dict[int, StudentMonitor] = {}
        self._last_snap: Dict[int, float] = {}
        self._wall0 = time.time()
        self._t0: Optional[float] = None
        self.last_seen_now: list = []     # [(person, monitor)] of the latest frame

    def process_frame(self, frame: np.ndarray, t: float) -> List[StudentEvent]:
        if self._t0 is None:
            self._t0 = t
        wall = lambda tt: self._wall0 + (tt - self._t0)
        events: List[StudentEvent] = []
        persons = self.detector(frame)
        by_id = {p.track_id: p for p in persons}
        self.last_seen_now = []

        for p in persons:
            mon = self.students.get(p.track_id)
            if mon is None:
                mon = self.students[p.track_id] = StudentMonitor(p.track_id, self.cfg, self.mapper)
            ev = mon.update(p, t)
            self.last_seen_now.append((p, mon))
            tid = p.track_id

            if ev and ev.kind == "confirmed":
                eid = self.logger.open_event(ev, wall(ev.start_t))
                self._snap(frame, p, mon, eid, t)
                events.append(ev)
            elif ev and ev.kind == "ended":
                self.logger.close_event(ev)
                events.append(ev)
            elif mon.dwell.confirmed and tid in self.logger._open:
                if t - self._last_snap.get(tid, t) >= self.cfg.snapshot_interval_s:
                    self._snap(frame, p, mon, self.logger.event_id_of(tid), t)

        # tracks that vanished mid-event: close them after the lost timeout
        for tid, mon in list(self.students.items()):
            if tid in by_id:
                continue
            ev = None
            if mon.dwell.confirmed:
                tr = mon.dwell.update(t, None, mon.threshold)
                if tr and tr.kind == "ended":
                    ev = StudentEvent("ended", tid, mon.seat_id,
                                      mon.votes.most_common(1)[0][0] if mon.votes else "unspecified",
                                      tr.start_t, tr.t, tr.duration, 0.0, mon.threshold)
                    self.logger.close_event(ev)
                    events.append(ev)
            if t - mon.last_seen > self.FORGET_AFTER_S and not mon.dwell.confirmed:
                del self.students[tid]
        return events

    def _snap(self, frame, person, mon: StudentMonitor, eid: int, t: float) -> None:
        k = self.logger.n_snapshots(person.track_id)
        path = self.logger.snapshot_path(eid, k)
        label = f"{mon.seat_id} {max(mon.votes, key=mon.votes.get) if mon.votes else '?'} " \
                f"th={mon.theta_hat if mon.theta_hat is not None else 0:.0f}/{mon.threshold:.0f}"
        save_snapshot(frame, person, label, path)
        self.logger.add_snapshot(person.track_id, path)
        self._last_snap[person.track_id] = t

    def draw_live(self, frame: np.ndarray) -> np.ndarray:
        """Draw boxes, face triangle and status text on the live window.
        green = normal, orange = angle above threshold (timer running), red = confirmed event."""
        for p, mon in self.last_seen_now:
            x1, y1, x2, y2 = p.box.astype(int)
            confirmed = mon.dwell.confirmed
            if confirmed:
                color, status = (0, 0, 255), "EVENT"
            elif mon.dwell.indicator:
                color, status = (0, 165, 255), "turning?"
            elif mon.state is FaceState.LOST:
                color, status = (160, 160, 160), "undetermined"
            elif mon.state is FaceState.DOWN:
                color, status = (255, 200, 0), "looking down (ignored)"
            else:
                color, status = (0, 200, 0), "OK"
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            g = mon.gate
            if g is not None and g.nose is not None:
                tri = np.array([g.nose, g.left, g.right], dtype=np.int32)
                cv2.polylines(frame, [tri], True, (0, 255, 255), 1)
            for (kx, ky), c in zip(p.xy, p.conf):
                if c >= self.cfg.c_min:
                    cv2.circle(frame, (int(kx), int(ky)), 3, (255, 255, 0), -1)
            th = mon.theta_hat
            txt = f"{mon.seat_id} {status}"
            if th is not None:
                txt += f"  angle {th:.0f}/{mon.threshold:.0f}  timer {mon.tau:.1f}/{self.cfg.tau_crit:.1f}s"
            cv2.putText(frame, txt, (max(5, x1), max(20, y1 - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)
            c = p.conf
            dbg = (f"{mon.state.value} | nose {c[0]:.2f} eyes {c[1]:.2f}/{c[2]:.2f} "
                   f"ears {c[3]:.2f}/{c[4]:.2f} sh {c[5]:.2f}/{c[6]:.2f}")
            if mon.drop_ratio is not None:
                dbg += f" drop {mon.drop_ratio:.2f}"
            cv2.putText(frame, dbg, (max(5, x1), min(frame.shape[0] - 8, y2 + 18)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1)
        return frame


# ==============================================================================
# PART 12 - Command-line runner
# ==============================================================================
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="0", help="camera index or video file")
    ap.add_argument("--config", default=None)
    ap.add_argument("--homography", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--show", action="store_true")
    ap.add_argument("--stride", type=int, default=1, help="process every k-th frame (video files)")
    ap.add_argument("--drive-creds", default=None)
    ap.add_argument("--drive-folder", default=None)
    a = ap.parse_args()

    cfg = Config.load(a.config) if a.config else Config()
    if a.homography:
        cfg.homography_path = a.homography
    if a.out:
        cfg.output_dir = a.out
    os.makedirs(cfg.output_dir, exist_ok=True)

    pipe = InvigilationPipeline(cfg)
    uploader = None
    if a.drive_creds and a.drive_folder:
        uploader = DriveUploader(a.drive_creds, a.drive_folder,
                                 os.path.join(cfg.output_dir, "drive_state.json"))
    sync = SyncWorker(cfg.output_dir, uploader)
    sync.start()

    live = a.source.isdigit()
    cap = cv2.VideoCapture(int(a.source) if live else a.source)
    if not cap.isOpened():
        raise SystemExit(f"ERROR: cannot open '{a.source}'. Check the file name/path "
                         "(is it in this folder? is the extension really .mp4?).")
    if live:
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)            # avoid growing latency at ~6 FPS
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)

    n, t_start, fps_ema = 0, time.time(), 0.0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            n += 1
            if not live and n % a.stride:
                continue
            t = time.monotonic() if live else cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
            t_a = time.perf_counter()
            for ev in pipe.process_frame(frame, t):
                print(f"[{ev.kind}] {ev.seat_id} {ev.behaviour} "
                      f"dur={ev.duration:.1f}s theta={ev.theta:.0f}/{ev.threshold:.0f}")
            dt = time.perf_counter() - t_a
            fps_ema = 1 / dt if fps_ema == 0 else 0.9 * fps_ema + 0.1 / dt
            if a.show:
                pipe.draw_live(frame)
                cv2.putText(frame, f"{fps_ema:.1f} FPS", (10, 25),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                cv2.imshow("invigilator", cv2.resize(frame, None, fx=0.5, fy=0.5))
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    finally:
        cap.release()
        sync.stop()
        print(f"processed {n} frames in {time.time()-t_start:.0f}s, last FPS ~{fps_ema:.1f}")


if __name__ == "__main__":
    main()
