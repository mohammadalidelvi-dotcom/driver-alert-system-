"""collect_data.py - record YOUR labelled sessions for training (the data for your report).

  python collect_data.py

Keys (the key sets the label AND the simulated cabin sensors):
   n  NORMAL    - drive attentively            (sensors: clean air)
   d  DROWSY    - ACT drowsy: slow blinks, yawns, head nods
   i  IMPAIRED  - ACT impaired: head sway, unfocused gaze  (sensors: alcohol rising)
   h  HAZARD    - sensors: smoke + heat rising (look normal)
   p  pause/resume          c recalibrate          q quit and save
Records 5 samples/s to data/real_sessions.csv, one new session id per run.
Tips: do 10+ runs of 3-5 minutes; vary lighting, glasses on/off and different people.
Never drink alcohol for this - act the behaviour instead.
"""
import csv, os, time
import cv2
import numpy as np
import config as C
from data import FEATURES, HZ
from ml import build_vector
from sensors import SensorHub, Simulator, make_source
from vision import DriverFaceAnalyzer

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "real_sessions.csv")
SCEN = {"n": "normal", "d": "normal", "i": "drunk", "h": "fire"}
LABEL = {"n": 0, "d": 1, "i": 2, "h": 3}
NAMES = ["NORMAL", "DROWSY", "IMPAIRED", "HAZARD"]


def main():
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    new = not os.path.exists(OUT)
    f = open(OUT, "a", newline="")
    w = csv.writer(f)
    if new:
        w.writerow(["session", "t", "label"] + FEATURES)
    session = time.strftime("%Y%m%d-%H%M%S")
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise SystemExit("Cannot open webcam.")
    analyzer, source = DriverFaceAnalyzer(), make_source()
    sim = source if isinstance(source, Simulator) else None
    hub = SensorHub(source); hub.start()
    label, paused, last, t0 = 0, False, 0.0, time.time()
    counts = np.zeros(4, int)

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.flip(frame, 1)
        face, frame = analyzer.process(frame)
        s = hub.latest
        now = time.time()
        if face and face.calibrated and face.quality_ok and s.valid and s.healthy and not paused and now - last >= 1.0 / HZ:
            last = now
            w.writerow([session, f"{now - t0:.2f}", label] + [f"{v:.5f}" for v in build_vector(face, s)])
            counts[label] += 1
        msg = "calibrating - look at the camera" if (face and not face.calibrated) else \
              "NO FACE" if not face else ("BAD INPUT: " + face.quality_msg if not face.quality_ok else "SENSOR FAULT" if not s.healthy else "PAUSED" if paused else f"RECORDING: {NAMES[label]}")
        cv2.rectangle(frame, (0, 0), (frame.shape[1], 54), (30, 30, 30), -1)
        cv2.putText(frame, msg, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        cv2.putText(frame, "samples  " + "  ".join(f"{n[0]}:{c}" for n, c in zip(NAMES, counts)),
                    (8, 46), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        cv2.imshow("collect data  [n d i h  p pause  c recal  q quit]", frame)
        k = cv2.waitKey(1) & 0xFF
        if k == ord("q"):
            break
        if k == ord("p"):
            paused = not paused
        if k == ord("c"):
            analyzer.reset()
        if chr(k) in LABEL:
            label = LABEL[chr(k)]
            if sim:
                sim.set(SCEN[chr(k)])
    f.close(); hub.stop(); cap.release(); cv2.destroyAllWindows()
    print(f"saved {counts.sum()} samples to {OUT}   (per class: {dict(zip(NAMES, counts.tolist()))})")


if __name__ == "__main__":
    main()
