"""extract_from_videos.py - turn REAL labelled videos into training data (no live camera needed).

Folder layout (the folder name is the label):
    videos/normal/*.mp4     videos/drowsy/*.mp4     videos/impaired/*.mp4
Works with your own phone/webcam recordings, or clips cut from public datasets:
    YawDD (yawning vs normal driving), NTHU-DDD (drowsy driving), DROZY, UTA-RLDD ...
Run:
    python extract_from_videos.py videos --out data/real_sessions.csv [--sim-sensors]

The same vision pipeline as the live app is used, driven by VIDEO time (not wall-clock),
only good-quality frames are kept, features are sampled at 5 Hz.
Videos carry no cabin sensors, so sensor columns are filled with clean-air values
(or, with --sim-sensors, simulated: alcohol high for 'impaired', smoke/heat for 'hazard').
"""
import argparse, csv, glob, os
import cv2
import numpy as np
from data import FEATURES, HZ
from ml import build_vector
from sensors import SensorReading
from vision import DriverFaceAnalyzer

LABELS = {"normal": 0, "drowsy": 1, "impaired": 2, "hazard": 3}
EXT = ("*.mp4", "*.avi", "*.mov", "*.mkv", "*.m4v")


def sensors_for(label, sim, rng):
    s = SensorReading(temp=28 + rng.normal(0, .1), hum=45, alcohol=0.001, smoke=8 + abs(rng.normal(0, 2)),
                      air=420 + rng.normal(0, 10), valid=True)
    if sim and label == 2:
        s.alcohol = 0.30 + abs(rng.normal(0, .1))
    if sim and label == 3:
        s.smoke, s.temp, s.temp_rate, s.air = 300 + abs(rng.normal(0, 80)), 42, 6.0, 1200
    return s


def process_video(path, label, analyzer, writer, session, offset, sim, rng):
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    analyzer.reset()
    n, last, rows = 0, -1e9, 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        t = offset + n / fps                                  # video time, monotonic across files
        n += 1
        if frame.shape[1] > 960:
            frame = cv2.resize(frame, (960, int(frame.shape[0] * 960 / frame.shape[1])))
        face, _ = analyzer.process(frame, now=t)
        if face and face.calibrated and face.quality_ok and t - last >= 1.0 / HZ:
            last = t
            x = build_vector(face, sensors_for(label, sim, rng))
            writer.writerow([session, f"{t - offset:.2f}", label] + [f"{v:.5f}" for v in x])
            rows += 1
    cap.release()
    return offset + n / fps + 2.0, rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder"); ap.add_argument("--out", default="data/real_sessions.csv")
    ap.add_argument("--sim-sensors", action="store_true")
    a = ap.parse_args()
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    new = not os.path.exists(a.out)
    f = open(a.out, "a", newline="")
    w = csv.writer(f)
    if new:
        w.writerow(["session", "t", "label"] + FEATURES)
    analyzer, rng, offset, total = DriverFaceAnalyzer(), np.random.default_rng(0), 0.0, {}
    for name, label in LABELS.items():
        files = sorted(sum((glob.glob(os.path.join(a.folder, name, e)) for e in EXT), []))
        for p in files:
            offset, rows = process_video(p, label, analyzer, w, f"{name}_{os.path.splitext(os.path.basename(p))[0]}",
                                         offset, a.sim_sensors, rng)
            total[name] = total.get(name, 0) + rows
            print(f"{name:9s} {os.path.basename(p):30s} {rows:5d} samples")
    f.close()
    print("done:", total or "no videos found - check the folder layout", "->", a.out)


if __name__ == "__main__":
    main()
