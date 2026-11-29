# YOLO26 Hand Gesture Recognition for Game Control

Real-time webcam detection of hand gestures with a YOLO26 (nano) model fine-tuned on a subset of [HaGRID](https://github.com/hukenovs/hagrid) with the goal of controlling a simple video game with gestures.


**Gesture classes:** `call`, `dislike`, `fist`, `like`, `ok`, `palm`, `peace`, `rock`, `stop`.

## How to use

### Step 1: Train in Colab
Download release v0.2.0, which contains the 9-class HaGRID dataset. Also make a copy of `02_yolo26n_hagrid_9class_full_export.ipynb` and open it in Google Colab (set the runtime to a GPU). The notebook:
- reads custom HaGRID subset images and converts the boxes to YOLO format,
- fine-tunes `yolo26n.pt` (YOLO26 nano) for up to 100 epochs at 640 px with early stopping (our run stopped at epoch 82; best weights from epoch 72),
- saves results and `yolo26n_hagrid9_best.pt` to your Google Drive.

Download `yolo26n_hagrid9_best.pt` from Drive and place it in `weights/`. A trained copy is already included if you only want to run inference.

### Step 2 (optional): Run inference locally

#### Step 2a: Demo gesture detection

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
The model `yolo26n_hagrid9_best.pt` is evaluated in two ways: **static image evaluation** on a held-out test set of the HaGRID subset in [releases](https://github.com/a-bettilyon/hgr-game-control/releases#release-v0.2.0), and **real-time video evaluation** on recorded video clips.

To run static testing for precision, recall, mAP50 and mAP50-95 across all classes:

```bash
python generate_results_static.py
```

To run video-based testing for per-frame latency, FPS, detection stability, and mean confidence:

```bash
python real_time_test.py
```

Note that the evaluation clips are not distributed with this repo. Record your own (see `videos/README.md`). Static and video-based results can be viewed below in the **Results** section, with video-based results analyzed on clips recorded by the author that are not distributed.


### Step 3: Video game control (in progress)



## Results

We evaluate the model `yolo26n_hagrid9_best.pt` two ways: **static image evaluation** on a held-out test set, and **real-time video evaluation** on recorded video clips.

### Static image evaluation (test set)

These scores are optimistic. Test images come from the same dataset and capture style as training, so real webcam performance can differ. Note that Images and Instances are equal because each image contains one labeled hand.

| Class   | Images | Instances | Precision | Recall | mAP50 | mAP50-95 |
|---------|-------:|----------:|----------:|-------:|------:|---------:|
| **all** | 1563 | 1563 | 0.993 | 0.992 | 0.993 | 0.871 |
| call    | 171 | 171 | 0.987 | 1.000 | 0.994 | 0.857 |
| dislike | 169 | 169 | 0.998 | 1.000 | 0.995 | 0.865 |
| fist    | 176 | 176 | 1.000 | 0.997 | 0.995 | 0.839 |
| like    | 192 | 192 | 1.000 | 0.991 | 0.995 | 0.854 |
| ok      | 157 | 157 | 1.000 | 0.997 | 0.995 | 0.901 |
| palm    | 140 | 140 | 0.983 | 0.971 | 0.991 | 0.911 |
| peace   | 203 | 203 | 0.996 | 0.990 | 0.995 | 0.867 |
| rock    | 180 | 180 | 0.995 | 0.989 | 0.995 | 0.866 |
| stop    | 175 | 175 | 0.975 | 0.994 | 0.981 | 0.880 |

### Real-time video evaluation

Per-frame latency, FPS, detection stability, and mean confidence are computed on 9 short single-gesture clips (~5 s each, gesture held for ~3 s; 1,329 frames total), run at conf=0.25. Latency is the full model.predict() call per frame (preprocessing, inference, and postprocessing) on a single machine.

#### Overall

| Metric | Value |
|---|---|
| Videos / frames | 9 / 1,329 |
| Mean latency | 61.6 ms |
| Median latency | 56.1 ms |
| 95th percentile latency | 82.7 ms |
| Mean throughput | 16.2 FPS |
| Frames with a detection | 685 / 1,329 (51.5%) |
| Label switches | 27 (2.03 per 100 frames) |

#### Per-class detections

| Gesture | Frames detected | Mean confidence |
|---|---|---|
| call | 55 | 0.80 |
| dislike | 55 | 0.87 |
| fist | 85 | 0.87 |
| like | 93 | 0.88 |
| ok | 93 | 0.83 |
| palm | 79 | 0.71 |
| peace | 86 | 0.84 |
| rock | 74 | 0.87 |
| stop | 65 | 0.62 |

Note that clips include no-gesture stretches at the start and end, so the detection rate is not a recall measure. Additionally, label switches count changes between two consecutive detected labels (frames with no detection are ignored).

## Acknowledgements and licenses
- Dataset: [HaGRID](https://github.com/hukenovs/hagrid) (Kapitanov et al., WACV 2024). Please cite the paper and check the dataset license before reuse.
- Model and training tooling: [Ultralytics](https://github.com/ultralytics/ultralytics), licensed AGPL-3.0 (or under an enterprise license). Consider this when choosing a license for this repo.
