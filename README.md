# hgr-game-control

Main game controller is located in the yolov8 branch where setup instructions are listed. 
Weights and set up for YOLOv8 and V26n are in their respective branches with yolov8n weights also provided in yoloV8 branch

<img width="1009" height="797" alt="image" src="https://github.com/user-attachments/assets/fa400ba6-fe09-4eb0-9b35-c6456d75d39d" />


# Video Game Control using Hand Gesture Detection with YOLOv8 and YOLO26n


Real-time webcam hand-gesture detection used as a game controller. We fine-tune two object detectors, **YOLOv8** and **YOLO26n**, on a nine-class subset of the [HaGRID](https://github.com/hukenovs/hagrid) gesture dataset, compare them on a static test set and on short video clips, and use the detections to play a scroller-style game (Super Mario Bros. level 1) with hand gestures.

**Authors:** Asia Bettilyon, Christopher Shank, Anjana Korisal (California State Polytechnic University, Pomona)

**Gesture classes:** `call`, `dislike`, `fist`, `like`, `ok`, `palm`, `peace`, `rock`, `stop`

| Gesture | Game action |
|---|---|
| `like` | Move right |
| `dislike` | Move left |
| `peace` | Jump |
| `stop` | Shoot fireball |

The other five classes are trained and evaluated but not mapped to an action.

---

## Repository layout

```
hgr-game-control/
├── README.md                   <- you are here
├── yolo26/                     <- YOLO26n training, evaluation, and live demo
│   ├── README.md               <- full YOLO26n instructions and results
│   ├── notebooks/              <- Colab training notebooks (pilot subset, full 9-class)
│   ├── weights/                <- yolo26n_hagrid9_best.pt (trained weights)
│   ├── live_gesture_demo.py    <- webcam demo with boxes, labels, and FPS
│   ├── generate_results_static.py   <- test-set precision / recall / mAP
│   ├── real_time_test.py       <- per-frame latency and stability on video clips
│   ├── videos/                 <- put your own evaluation clips here (not included)
│   ├── assets/                 <- confusion matrix and training curves
│   └── requirements.txt
└── yolov8/                     <- YOLOv8 weights and the game controller
    ├── README.md               <- full YOLOv8 setup and results
    ├── Main.py                 <- launches the game, maps detections to key presses
    ├── Detect.py               <- webcam capture and YOLOv8 inference
    ├── format.py               <- exports weights to OpenVINO (for Intel XPU)
    ├── best.pt, YOLOv8_Weights.pt   <- trained YOLOv8 weights
    └── Mario-Level-1-master.zip     <- the game (see Credits)
```
---

## Dataset

Both models are trained on the same custom nine-class subset of HaGRID, converted to YOLO format. The dataset is available from the [Releases page](https://github.com/a-bettilyon/hgr-game-control/releases) (the `dataset` release, and `v0.2.0` for the 9-class split used in the notebooks). Each image contains one labeled hand. The held-out test split has **1,563 images**, between 140 and 203 per class.

---

## Quick start

### Run the YOLO26n live demo (any OS)

```bash
git clone https://github.com/a-bettilyon/hgr-game-control.git
cd hgr-game-control/yolo26
pip install -r requirements.txt
python live_gesture_demo.py          # press q to quit
```

Useful flags: `--cam 1` (pick another webcam), `--conf 0.5`, `--device cpu`. See [`yolo26/README.md`](yolo26/README.md) for troubleshooting.

### Play the game with gestures (Windows)

The game controller lives in [`yolov8/`](yolov8/). It uses `pydirectinput` to send key presses, so it targets Windows. In short: install `ultralytics` and PyTorch, unzip the game, point `Detect.py` at your weights and `Main.py` at the game folder, then run `Main.py`. The full walkthrough, including the XPU/OpenVINO option, is in [`yolov8/README.md`](yolov8/README.md).

---

## Results summary

All numbers below come from the per-model READMEs, which have the per-class breakdowns.

### Static test set (1,563 images)

| Model | Precision | Recall | mAP50 | mAP50-95 |
|---|---:|---:|---:|---:|
| YOLOv8 | 0.995 | 0.993 | 0.993 | 0.863 |
| YOLO26n | 0.993 | 0.992 | 0.993 | 0.871 |

Both models are near ceiling on mAP50, so the difference shows up in the stricter mAP50-95 (YOLO26n +0.008). These scores are optimistic: test images share the dataset's capture style, so webcam performance can differ.

### Real-time video (9 clips, 1,329 frames, `conf=0.25`)

| Metric | YOLOv8 | YOLO26n |
|---|---:|---:|
| Mean latency | 47.1 ms | 61.6 ms |
| Median latency | 39.6 ms | 56.1 ms |
| 95th percentile latency | 72.8 ms | 82.7 ms |
| Mean throughput | 21.2 FPS | 16.2 FPS |
| Frames with a detection | 693 / 1,329 (52.1%) | 685 / 1,329 (51.5%) |
| Label switches | 30 (2.26 / 100 frames) | 27 (2.03 / 100 frames) |

Latency is the wall-clock time of one `model.predict()` call per frame (preprocessing, inference, and postprocessing). It excludes frame capture, display, and key presses, so it is model latency, not gesture-to-action delay. It depends on the hardware and runtime, so re-run `real_time_test.py` on your own machine before comparing.

Evaluation clips are about 5 s each, with the gesture held for roughly 3 s and no-gesture stretches at the start and end, so the detection rate is not a recall measure. The clips are not distributed; see [`yolo26/videos/README.md`](yolo26/videos/README.md) to record your own.

---

## Reproducing the evaluation

```bash
cd yolo26                              # or copy the scripts next to your YOLOv8 weights
python generate_results_static.py      # precision, recall, mAP50, mAP50-95 on the test split
python real_time_test.py               # latency, FPS, detection stability on videos/*.mp4
```

Edit the weights path at the top of each script (`weights/yolo26n_hagrid9_best.pt` or `yolov8/YOLOv8_Weights.pt`), and point `generate_results_static.py` at the `data.yaml` of the dataset from the Releases page.

---

## Report

The accompanying paper, *Video Game Control Using Hand Gesture Detection with YOLOv8 and YOLO26n*, covers the architectures of both models (backbone, neck, head, and loss functions), the evaluation protocol, and a discussion of real-time suitability. The report in Overleaf format and PDF format is available in [`report/`](report/).

---

## Credits and licenses

- **Dataset:** [HaGRID](https://github.com/hukenovs/hagrid) (Kapitanov et al., WACV 2024). Please cite the paper and check the dataset license before reuse.
- **Models and training tooling:** [Ultralytics](https://github.com/ultralytics/ultralytics), licensed AGPL-3.0 (or under an enterprise license). Keep this in mind when choosing a license for this repository.
- **Game:** `yolov8/Mario-Level-1-master.zip` is a third-party Super Mario Bros. level 1 clone for Python. Check its original repository for its license and credit its author before redistributing it.
- This repository does not yet include a `LICENSE` file.

## Citation

```bibtex
@misc{bettilyon2026gesturegame,
  author = {Bettilyon, Asia and Shank, Christopher and Korisal, Anjana},
  title  = {Video Game Control Using Hand Gesture Detection with {YOLOv8} and {YOLO26n}},
  year   = {2026},
  howpublished = {\url{https://github.com/a-bettilyon/hgr-game-control}}
}
```

