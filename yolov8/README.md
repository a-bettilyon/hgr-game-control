# YOLOv8 Hand Gesture Recognition for Game Control

Real-time webcam detection of hand gestures with a YOLOv8 model fine-tuned on a subset of [HaGRID](https://github.com/hukenovs/hagrid) with the goal of controlling a simple video game with gestures.


**Gesture classes:** `call`, `dislike`, `fist`, `like`, `ok`, `palm`, `peace`, `rock`, `stop`.

## How to use

### Step 1: Train

### Step 2: Run inference locally

#### Step 2a (optional): Demo gesture detection 

Run `live_gesture_demo.py`:

```bash
git clone https://github.com/a-bettilyon/hgr-game-control.git
cd hgr-game-control
conda env create -f environment.yml
conda activate gesture-control
python live_gesture_demo.py
```

Click the video window and press `q` or `Esc` to quit.

**Troubleshooting**
- *Window never appears or closes instantly:* try `--cam 1`. If an iPhone is nearby, macOS may treat it as camera 0 (Continuity Camera); disconnect it.
- *`No module named ultralytics`:* activate the `gesture-control` environment in the same terminal first.
- Make sure to allow camera access for your terminal in settings.

#### Step 2b: Static and video-based testing
The model `YOLOv8_Weights.pt` is evaluated in two ways: **static image evaluation** on a held-out test set of the HaGRID subset in [releases](https://github.com/a-bettilyon/hgr-game-control/releases#release-v0.2.0), and **real-time video evaluation** on recorded video clips.

To run static testing for precision, recall, mAP50 and mAP50-95 across all classes:

```bash
python generate_results_static.py
```

To run video-based testing for per-frame latency, FPS, detection stability, and mean confidence:

```bash
python real_time_test.py
```

**Make sure to swap out the default weights path with the path to your desired weights.** Note that the evaluation clips are not distributed with this repo. Record your own (see `videos/README.md`). Static and video-based results can be viewed below in the **Results** section, with video-based results analyzed on clips recorded by the author that are not distributed.


### Step 3: Video game control


## Results

We evaluate the model `YOLOv8_Weights.pt` two ways: **static image evaluation** on a held-out test set, and **real-time video evaluation** on recorded video clips.

### Static image evaluation (test set)

These scores are optimistic. Test images come from the same dataset and capture style as training, so real webcam performance can differ. Note that Images and Instances are equal because each image contains one labeled hand.

| Class   | Images | Instances | Box(P) | R     | mAP50 | mAP50-95 |
|---------|--------|-----------|--------|-------|-------|----------|
| **all** | 1563   | 1563      | 0.995  | 0.993 | 0.993 | 0.863    |
| call    | 171    | 171       | 0.992  | 1.000 | 0.994 | 0.845    |
| dislike | 169    | 169       | 0.994  | 0.993 | 0.995 | 0.840    |
| fist    | 176    | 176       | 0.999  | 1.000 | 0.995 | 0.845    |
| like    | 192    | 192       | 1.000  | 0.995 | 0.995 | 0.848    |
| ok      | 157    | 157       | 0.997  | 0.987 | 0.995 | 0.891    |
| palm    | 140    | 140       | 0.997  | 0.979 | 0.992 | 0.912    |
| peace   | 203    | 203       | 1.000  | 0.998 | 0.995 | 0.858    |
| rock    | 180    | 180       | 1.000  | 0.984 | 0.995 | 0.859    |
| stop    | 175    | 175       | 0.976  | 1.000 | 0.983 | 0.871    |


### Real-time video evaluation (in progress)

Per-frame latency, FPS, detection stability, and mean confidence are computed on 9 short single-gesture clips (~5 s each, gesture held for ~3 s; 1,329 frames total), run at conf=0.25. Latency is the full model.predict() call per frame (preprocessing, inference, and postprocessing) on a single machine.

#### Overall

| Metric | Value |
|---|---|
| Videos / frames | 9 / 1329 |
| Mean latency | 47.1 ms |
| Median latency | 39.6 ms |
| 95th percentile latency | 72.8 ms |
| Mean throughput | 21.2 FPS |
| Frames with a detection | 693 / 1329 (52.1%) |
| Label switches | 30 (2.26 per 100 frames) |

#### Per-class detections

| Gesture | Frames detected | Mean confidence |
|---|---|---|
| call | 51 | 0.56 |
| dislike | 55 | 0.90 |
| fist | 59 | 0.88 |
| like | 93 | 0.90 |
| ok | 96 | 0.86 |
| palm | 74 | 0.83 |
| peace | 86 | 0.89 |
| rock | 75 | 0.89 |
| stop | 74 | 0.75 |

Note that clips include no-gesture stretches at the start and end, so the detection rate is not a recall measure. Additionally, label switches count changes between two consecutive detected labels (frames with no detection are ignored).

## Acknowledgements and licenses
- Dataset: [HaGRID](https://github.com/hukenovs/hagrid) (Kapitanov et al., WACV 2024). Please cite the paper and check the dataset license before reuse.
- Model and training tooling: [Ultralytics](https://github.com/ultralytics/ultralytics), licensed AGPL-3.0 (or under an enterprise license). Consider this when choosing a license for this repo.

