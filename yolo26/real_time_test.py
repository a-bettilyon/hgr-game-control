import time
import cv2
from ultralytics import YOLO
from pathlib import Path
import numpy as np

model = YOLO("weights/yolo26n_hagrid9_best.pt")

all_times = []                 # latency of every frame, all videos
all_confs = {}                 # class -> confidences, all videos
total_frames_all = 0
total_detected = 0
total_switches = 0

for video_path in sorted(Path("videos").glob("*.mp4")):     #search videos folder for mp4 files
    print(f"\n=== {video_path.name} ===")
    cap = cv2.VideoCapture(str(video_path))

    #opencv for video stats
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise SystemExit(f"Could not open video file {video_path}. Check the path and file permissions.")

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)

    print(f"Video FPS: {fps}, Total Frames: {total_frames}")

    times = []
    labels = []
    confs = {}  

    frame_index = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break

        start = time.perf_counter()
        result = model.predict(frame, conf=0.25, verbose=False)[0]
        times.append(time.perf_counter() - start)

        if len(result.boxes) > 0:
            best = int(result.boxes.conf.argmax())          # most confident box
            name = result.names[int(result.boxes.cls[best])]
            confs.setdefault(name, []).append(float(result.boxes.conf[best]))
            labels.append(name)
        else:
            labels.append("none")

        frame_index += 1

    cap.release()
    print(f"Processed {frame_index} frames from the video.")

    # --- core statistics ---
    avg_ms = 1000 * sum(times) / len(times)
    detected = sum(1 for l in labels if l != "none")
    switches = sum(1 for a, b in zip(labels, labels[1:]) if a != "none" and b != "none" and a != b)

    first = next((i for i, l in enumerate(labels) if l != "none"), None)
    last = next((i for i, l in reversed(list(enumerate(labels))) if l != "none"), None)

    print(f"First detection: frame {first}")
    print(f"Last detection: frame {last}")
    print(f"Frames with a detection: {detected}/{frame_index} ({100 * detected / frame_index:.1f}%)")


    print(f"Average latency: {avg_ms:.1f} ms/frame ({1000 / avg_ms:.1f} FPS vs {fps:.1f} FPS source)")
    print(f"Label switches between consecutive detections: {switches}")
    for name, c in confs.items():
        print(f"  {name}: {len(c)} frames, mean confidence {sum(c) / len(c):.2f}")

    all_times += times
    total_frames_all += frame_index
    total_detected += detected
    total_switches += switches
    for name, c in confs.items():
        all_confs.setdefault(name, []).extend(c)

ms = np.array(all_times) * 1000
print("\n=== OVERALL (all videos) ===")
print(f"Videos: {len(list(Path('videos').glob('*.mp4')))}, frames: {total_frames_all}")
print(f"Latency: mean {ms.mean():.1f} ms, median {np.median(ms):.1f} ms, p95 {np.percentile(ms, 95):.1f} ms")
print(f"Mean FPS: {1000 / ms.mean():.1f}")
print(f"Frames with a detection: {total_detected}/{total_frames_all} ({100 * total_detected / total_frames_all:.1f}%)")
print(f"Label switches: {total_switches} ({total_switches / total_frames_all * 100:.2f} per 100 frames)")
for name, c in sorted(all_confs.items()):
    print(f"  {name}: {len(c)} frames, mean confidence {sum(c) / len(c):.2f}")
