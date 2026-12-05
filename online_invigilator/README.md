# Online Invigilator

Part of the **Invigilator** dual-mode exam monitoring suite. **Online Invigilator** is a lightweight, GPU-free computer vision and linear-algebraic system for automated **online exam proctoring**. Built with **OpenVINO (YOLOv8n-Pose)**, **MediaPipe (Face Mesh & Hands)**, **YOLO-World**, and **CLIP (ViT-B/32)**, it runs in real time on standard CPU hardware and supports live webcam monitoring, single-video inspection, and 30-frame window dataset evaluation.

---

## Detected Behaviors

Every raw detection signal passes through baseline calibration, temporal smoothing (median + EMA), Schmitt-trigger hysteresis, and dwell-time timers ($\tau_{\text{crit}}$) to suppress false alarms:

| Behavior Label | Detection Method | Dwell Time ($\tau_{\text{crit}}$) |
| :--- | :--- | :---: |
| `CAMERA_BLOCKED` | Downsampled grayscale mean & standard deviation check | `0.40s` |
| `CANDIDATE_MISSING` | Zero valid upper-body detections after ghost-limb/area filtering | `0.40s` |
| `MULTIPLE_PEOPLE_DETECTED` | More than one valid person detected in frame | `0.35s` |
| `LOOKING_LEFT` / `LOOKING_RIGHT` / `LOOKING_BACKWARD` | YOLOv8n-Pose eye/ear triangle angles + dot-product projection | `0.40s` |
| `LOOKING_DOWN` | MediaPipe Face Mesh pitch ratio + pose-based downward head tilt | `2.20s` |
| `EYES_LEFT` / `EYES_RIGHT` / `EYES_UP` / `EYES_DOWN` | MediaPipe Face Mesh refined iris landmarks | `0.55s` |
| `HANDS_NOT_VISIBLE` | MediaPipe Hands (`480x360`) + 5-frame $L_2$ wrist stabilization | `2.10s` |
| `PHONE_DETECTED` | YOLO-World proposals verified by CLIP (separates phones from calculators) | `0.40s` |

---

## Architecture & Linear-Algebraic Foundation

To achieve real-time CPU performance (~25.9 FPS), the pipeline interleaves heavy modules:
* **Every frame:** OpenVINO-exported `yolov8n-pose` (`384px`) for person counting and head-yaw geometry.
* **Even frames:** MediaPipe Hands (`480x360`) with a multi-track `WristStabilizer`.
* **Odd frames:** MediaPipe Face Mesh (`320x240`) with refined iris landmarks for pitch and gaze.
* **Background / Throttled:** YOLO-World (`yolov8s-worldv2.pt`) + CLIP `ViT-B/32` runs asynchronously at **4 Hz** on live feeds (and every 3rd frame on recorded videos) to separate prohibited smartphones from permitted scientific calculators.

### Core Linear Algebra (`main.py`)
1. **Head-Turn Angles (`angle_atan2`):** Computes facial keypoint angles from 2D vectors $\mathbf{u} = \mathbf{v}_1 - \mathbf{v}_0$ and $\mathbf{w} = \mathbf{v}_2 - \mathbf{v}_0$ via $\theta = \operatorname{atan2}(\vert{}\mathbf{u} \times \mathbf{w}\vert{}, \mathbf{u} \cdot \mathbf{w})$.
2. **Directional Projection:** Resolves left/right turn direction from the sign of $(\mathbf{p}_{\text{nose}} - \mathbf{p}_{\text{mid}}) \cdot (\mathbf{p}_2 - \mathbf{p}_1)$.
3. **Wrist Stabilization (`WristStabilizer`):** Matches wrists across frames by minimizing $\Vert{}\mathbf{w}_t - \mathbf{w}_{t-1}\Vert{}_2$ and averaging over a 5-frame sliding window.
4. **CLIP Device Verification (`ClipDeviceVerifier`):** Computes cosine similarities between $L_2$-normalized crop and text embeddings via $\mathbf{S} = \hat{\mathbf{F}}_{\text{img}}\hat{\mathbf{F}}_{\text{text}}^T$.

---

## Installation

```bash
git clone [https://github.com/mostafamagdy31206-cmyk/invigilator.git](https://github.com/mostafamagdy31206-cmyk/invigilator.git)
cd invigilator/online_invigilator

python -m venv .venv
# Windows
.venv\Scripts\activate
# Linux / macOS
source .venv/bin/activate

pip install -r requirements.txt
```

**Model Weights:** Place `yolov8n-pose.pt` and `yolov8s-worldv2.pt` inside `online_invigilator/` (or let Ultralytics auto-download them on first run). On the first run, `yolov8n-pose.pt` is automatically exported to `yolov8n-pose_384_openvino_model/` for faster CPU inference.

---

## Usage

### 1. Live Webcam Proctoring
```bash
python main.py
```
* Press **`c`** to reset and recalibrate the neutral posture baseline (30-frame warm-up + 45-frame baseline).
* Press **`q`** to quit.

### 2. Single Video File
```bash
python main.py --video path/to/exam_clip.mp4
```

### 3. Dataset Evaluation (30-Frame Windows)
```bash
python main.py --dataset path/to/dataset
```

| Flag | Description |
| :--- | :--- |
| `--show` | Display the live annotated window during `--dataset` evaluation |
| `--ignore-hands` | Skip `HANDS_NOT_VISIBLE` checks during dataset evaluation |
| `--ignore-pitch` | Skip `LOOKING_DOWN` checks during dataset evaluation |
| `--no-snapshots` | Disable saving cheating snapshots during dataset evaluation |

---

## Dataset Evaluation & Outputs

Ground truth is inferred from folder/file names (`normal`, `not_cheat`, `honest`, `clean` $\rightarrow 0$; `cheat`, `cheating`, `abnormal`, `suspicious` $\rightarrow 1$), or overridden via an optional `ground_truth.csv` (`video,label`) inside the dataset directory.

* Videos are evaluated in non-overlapping **30-frame windows** (`CLEAN_WINDOW_MAX_ABNORMAL = 6`).
* Running `--dataset` generates:
  * `dataset_evaluation_summary.csv` — Per-video outcomes, confusion matrix, metrics, and behavior breakdown.
  * `abnormal_events_timeline.csv` — Frame and timestamp log of all confirmed events.
  * `snapshots/` & `cheating_snapshots.csv` — Annotated evidence frames (up to 5 per event at 1.5s intervals).
  * `confusion_matrix.png` & `evaluation_metrics.png` — Evaluation charts.

---

## Key Parameters (`main.py`)

```python
EVAL_WINDOW_FRAMES = 30          # Frames per evaluation window
CLEAN_WINDOW_MAX_ABNORMAL = 6    # Max noisy frames allowed in a clean window
CALIB_DELAY_FRAMES = 30          # Warm-up frames before baseline calibration
CALIB_FRAMES = 45                # Frames averaged for neutral posture baseline
GAZE_X_THRESH = 0.12             # Horizontal iris gaze threshold
GAZE_Y_THRESH = 0.38             # Vertical iris gaze threshold
TAU_HANDS_SEC = 2.10             # Dwell time for HANDS_NOT_VISIBLE
CLIP_PHONE_MIN_PROB = 0.68       # CLIP confidence threshold for smartphones
CLIP_CALC_MIN_PROB = 0.42        # CLIP confidence threshold for calculators
```
