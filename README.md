# Invigilator: Dual-Mode GPU-Free Automated Exam Proctoring Suite

[![Python 3.10–3.12](https://img.shields.io/badge/Python-3.10--3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Inference: CPU-Only](https://img.shields.io/badge/Inference-CPU--Only-0071C5)](https://docs.openvino.ai/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

**Invigilator** is an open-source, GPU-free computer vision and linear-algebraic exam monitoring suite developed for both **remote online assessments** and **in-person classroom examinations** on standard CPU hardware. Both subsystems follow an advisory human-in-the-loop design—flagging sustained behavioral anomalies with timestamped evidence snapshots while leaving final decisions to human proctors.

---

## Repository Structure

```text
invigilator/
├── online_invigilator/       # Remote single-candidate webcam proctoring
│   ├── main.py
│   ├── requirements.txt
│   └── README.md
├── offline_invigilator/      # In-person multi-student classroom invigilation
│   ├── main.py
│   ├── requirements.txt
│   └── README.md
├── LICENSE
└── README.md
```

---

## Subsystem Comparison

| Feature | [Online Invigilator](online_invigilator/README.md) | [Offline Invigilator](offline_invigilator/README.md) |
| :--- | :--- | :--- |
| **Target Environment** | Remote / online exams (single candidate, webcam) | In-person classroom exams (25–30+ students, room camera) |
| **Core Models (CPU)** | YOLOv8n-Pose (OpenVINO) + MediaPipe Face Mesh & Hands + YOLO-World + CLIP (`ViT-B/32`) | YOLOv8n-Pose + ByteTrack Multi-Object Tracker |
| **Monitored Cues** | Head yaw & pitch, iris eye-gaze, hand visibility, smartphone vs. calculator, candidate absence, multiple people, camera obstruction | Sustained head turns (left, right, backward), position-aware dynamic thresholds, looking-down filtering |
| **Geometric / Algebraic Core** | `atan2` facial angles, dot-product yaw projection, $L_2$ wrist tracking, CLIP cosine-similarity matrix | `atan2` facial angles, dot-product yaw projection, Hartley-normalized DLT homography, least-squares $(\alpha, \beta)$ threshold model |
| **Temporal Filtering** | Baseline calibration + Median(5) + EMA + Schmitt-trigger hysteresis + dwell timers | Per-student baseline + Median(5) + EMA + Schmitt-trigger hysteresis + uninterrupted dwell timer |
| **Outputs & Evaluation** | Live HUD, 30-frame window dataset benchmark, confusion matrix & metric plots, CSV logs, snapshots | Live classroom HUD, per-seat `events.csv` & `events.xlsx`, periodic evidence snapshots, optional Drive sync |

---

## System Requirements

| Requirement | Minimum (CPU) | Recommended (CPU) | Optional (GPU) |
| :--- | :--- | :--- | :--- |
| **Processor** | Core i3 (8th Gen+) / 2–4 threads | Core i5 (10th Gen+) or Ryzen 5 (6+ cores) | Core i5 / Ryzen 5 |
| **Graphics** | Integrated (no GPU) | Integrated (no GPU) | NVIDIA GTX 1650 / RTX 3050 / T4 (4 GB+ VRAM) |
| **RAM** | 4–6 GB (~1 GB runtime) | 8 GB (~1 GB runtime) | 8–16 GB |
| **Storage** | 2–3 GB free | 3 GB free | 5 GB free (with saved logs/video) |
| **Throughput (Stride 1 / 2)** | 2.5–5 FPS / 5–10 FPS | 7–12 FPS / 14–24 FPS | 30–55 FPS / 60+ FPS |
| **Latency** | ~398 ms (2-thread CPU) | ~85–140 ms | ~18–33 ms |
| **Camera** | 720p @ 15–24 FPS | 1080p @ 24–30 FPS | 1080p @ 30 FPS (multi-camera) |
| **OS & Python** | Windows 10/11 or Ubuntu 20.04+ (Python 3.10–3.12) | Same | Same |
| **Capacity** | 1 camera / offline review | 1 classroom live (25–30 students) | Multiple classrooms live |

---

## Quick Navigation

* **Online Invigilator Setup & Usage:** [`online_invigilator/README.md`](online_invigilator/README.md)
* **Offline Invigilator Setup & Usage:** [`offline_invigilator/README.md`](offline_invigilator/README.md)

---

## Team & Supervision

**Project Team**
* Mostafa Magdy
* Omar Khaled
* Sama Walid
* Omar Ahmed
* NourAllah Mohamed
* Reem Tarek
* Khaled Abdelmohsen
* Sohila Yasser
* Ahmed Mohamed

**Supervisor:** Dr. Samah El-Shafie

---

## Citation

If you reference this repository in academic work or a technical appendix, please cite:

```bibtex
@software{invigilator_suite_2026,
  author  = {Ahmed, Omar and Khaled, Omar and Walid, Sama and Magdy, Mostafa and Mohamed, NourAllah and Tarek, Reem and Abdelmohsen, Khaled and Yasser, Sohila and Mohamed, Ahmed},
  title   = {Invigilator: Dual-Mode GPU-Free Automated Exam Proctoring Suite (Online and Offline Invigilator)},
  year    = {2026},
  note    = {Supervised by Dr. Samah El-Shafie},
  url     = {[https://github.com/mostafamagdy31206-cmyk/invigilator](https://github.com/mostafamagdy31206-cmyk/invigilator)}
}
```

---

## License

Released under the [MIT License](LICENSE).
