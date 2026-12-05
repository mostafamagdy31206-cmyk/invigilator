# Offline Invigilator

Part of the **Invigilator** dual-mode exam monitoring suite. **Offline Invigilator** is a self-contained, CPU-only computer vision system designed for **in-person classroom exam invigilation**. Using **YOLOv8n-Pose + ByteTrack on CPU**, scale-invariant angle geometry, homography-based position-aware thresholds, temporal filtering, and an uninterrupted dwell-time rule, it flags sustained head turns (left, right, and backward) for human review. The final decision always belongs to the invigilator.

Built upon the *GPU-Free Exam Invigilation System* methodology (extending Haider et al., 2025).

---

## Installation

**Prerequisites:** Python 3.10–3.12 (Windows or Ubuntu 20.04+). Pre-trained `yolov8n-pose.pt` weights download automatically on first run.

```bash
git clone [https://github.com/mostafamagdy31206-cmyk/invigilator.git](https://github.com/mostafamagdy31206-cmyk/invigilator.git)
cd invigilator/offline_invigilator

python -m venv .venv
# Windows
.venv\Scripts\activate
# Linux / macOS
source .venv/bin/activate

pip install -r requirements.txt
```

---

## Usage

### 1. Live Classroom Camera / Webcam
```bash
python main.py --source 0 --show
```

### 2. Recorded Exam Video
```bash
python main.py --source exam_room.mp4 --show
```

### 3. With Calibrated Config, Homography, or Frame Stride
```bash
python main.py --source exam_room.mp4 --config cfg.json --homography room.json --stride 2 --show
```
Press **`q`** with the video window focused to stop (or `Ctrl+C` in the terminal).

### Command-Line Arguments

| Flag | Default | Description |
| :--- | :---: | :--- |
| `--source` | `0` | Camera index (`0`) or path to a video file |
| `--show` | `False` | Display the live annotated monitoring window |
| `--stride` | `1` | Process every $k$-th frame for faster offline video review |
| `--config` | `None` | Path to a saved JSON configuration file |
| `--homography` | `None` | Path to a room homography JSON file (`H`, camera position, seats) |
| `--out` | `runs/exam` | Output directory for logs and evidence snapshots |
| `--drive-creds` | `None` | Optional Google service-account JSON for Drive sync |
| `--drive-folder` | `None` | Optional Google Drive folder ID for background upload |

---

## Pipeline & Mathematical Foundation (`main.py`)

```text
Camera Frame ──► YOLOv8n-Pose + ByteTrack (Boxes + 7 Keypoints + Persistent IDs)
             ──► Landmark Confidence Gate (Eyes / Ears / Shoulders)
             ──► Facial Triangle Angles (atan2) ──► Median(5) + EMA Smoothing
             ──► Position-Aware Dynamic Threshold ──► Schmitt-Trigger Hysteresis
             ──► Uninterrupted Dwell Timer ──► CSV + Excel Log + Annotated Snapshots
```

* **Scale- & Roll-Invariant Angles:** Computes interior triangle angles via $\theta = \operatorname{atan2}(\vert{}\mathbf{u} \times \mathbf{w}\vert{}, \mathbf{u} \cdot \mathbf{w})$ rather than pixel distances, remaining invariant to camera distance and head roll.
* **Signed Yaw Projection:** Resolves left vs. right turns via the normalized dot product $(\mathbf{n} - \mathbf{m}) \cdot (\mathbf{e}_R - \mathbf{e}_L) / \Vert{}\mathbf{e}_R - \mathbf{e}_L\Vert{}^2$, cross-checked against angle asymmetry $\Delta\theta = \theta_a - \theta_b$.
* **Position-Aware Dynamic Threshold:** Adjusts each student's threshold by floor distance $d_i$ and row alignment angle $\psi_i$ via Hartley-normalized DLT homography:
  $$\Theta_i = \Theta_0 + \alpha\,d_i + \beta\,\psi_i$$
  (defaults to $\alpha = \beta = 0$ when uncalibrated).
* **Hysteresis & Uninterrupted Dwell Time:** Dual thresholds ($\Theta_i \pm h/2$) with gap tolerance $g$ prevent boundary flicker, while the dwell timer resets whenever the angle drops below threshold so brief glances never accumulate.
* **Looking-Down Filtering:** Uses per-student baseline ear-to-shoulder drop (`down_ratio`) and weak nose confidence (`down_nose_conf`) to distinguish normal writing posture (*looking down*, ignored by default) from turning backward. Occluded frames are marked undetermined and never flagged.

---

## On-Screen Indicators

| Box Colour | Meaning |
| :--- | :--- |
| **Green** | Normal exam posture (`OK`) |
| **Orange** | Angle exceeds student threshold; dwell timer active (`turning?`) |
| **Red** | Dwell timer reached $\tau_{\text{crit}}$; event confirmed (`EVENT`) |
| **Light Blue** | Looking down (normal writing posture; ignored by default) |
| **Grey** | Undetermined (occluded / lost detection; never flagged) |

* **Top label:** Seat/track ID, status, `angle / threshold`, and `timer / tau_crit`.
* **Bottom diagnostic line:** Landmark gate state, keypoint confidences, and `drop` (head-bowing ratio).
* **Yellow triangle:** Active facial triangle (nose + eyes or nose + ears).

---

## Key Configuration Settings (`Config` in `main.py`)

| Setting | Default | Effect |
| :--- | :---: | :--- |
| `imgsz` / `det_conf` | `640` / `0.40` | YOLOv8n-Pose input resolution and detection threshold |
| `tau_crit` | `1.5 s` | Minimum uninterrupted turn duration to confirm an event |
| `theta0_eye` / `theta0_ear` | `60.0°` / `60.0°` | Base angle thresholds for eye and ear triangles |
| `hyst_band_h` / `gap_frames_g` | `4.0°` / `2` | Hysteresis bandwidth and reset gap tolerance |
| `c_min` / `shoulder_c_min` | `0.50` / `0.50` | Minimum keypoint confidences for landmark gating |
| `backward_with_ears` | `True` | Treat missing nose/eyes with visible shoulders as backward turn |
| `flag_looking_down` | `False` | Enable logging of downward head-tilt events |
| `down_nose_conf` / `down_ratio` | `0.20` / `0.85` | Heuristics separating normal writing from backward turns |
| `flip_lr` | `False` | Swap left/right labels for mirrored camera feeds |

---

## Outputs (`runs/exam/`)

* `events.csv` — Append-only event log (`event_id`, `status`, `seat_id`, `track_id`, `behaviour`, `start_time`, `duration_s`, `snapshots`).
* `events.xlsx` — Automatically regenerated spreadsheet summary updated in the background from `events.csv`.
* `snapshots/` — Annotated evidence frames saved upon confirmation and every `2.0s` while the event persists.

> **Privacy Notice:** Do not commit or share the `runs/` folder, as snapshots contain identifiable images of students.
