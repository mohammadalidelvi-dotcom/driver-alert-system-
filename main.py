"""main.py - run the Smart Driver Drowsiness & Cabin Safety System.

Keys:  1-5 simulator scenario (normal/drunk/fire/stuffy/crash)
       n / d / i / h  teach the model: this is NORMAL / DROWSY / IMPAIRED / HAZARD
       c recalibrate camera    q quit
"""
import time
import cv2
import numpy as np
import config as C
from sensors import SensorHub, Simulator, make_source
from vision import DriverFaceAnalyzer
from ml import OnlineBrain, build_vector, rule_label, fuse, CLASSES
from alerts import AlertManager, NAMES

GREEN, RED, YELLOW, GREY, WHITE = (60, 200, 60), (50, 50, 230), (0, 210, 255), (90, 90, 90), (240, 240, 240)
LEVEL_COL = [GREEN, YELLOW, (0, 140, 255), RED]
PW, PH = 440, 600


def put(img, text, x, y, scale=0.5, col=WHITE, th=1):
    cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, col, th, cv2.LINE_AA)


def tile(img, x, y, w, h, label, value, bad):
    cv2.rectangle(img, (x, y), (x + w, y + h), RED if bad else (40, 90, 40), -1)
    cv2.rectangle(img, (x, y), (x + w, y + h), WHITE, 1)
    put(img, label, x + 6, y + 16, 0.42)
    put(img, value, x + 6, y + h - 8, 0.55, WHITE, 1)


def bar(img, x, y, w, frac, col, label):
    put(img, label, x, y - 4, 0.42)
    cv2.rectangle(img, (x + 90, y - 14), (x + 90 + w, y), GREY, 1)
    cv2.rectangle(img, (x + 90, y - 14), (x + 90 + int(w * min(frac, 1)), y), col, -1)


def draw_panel(f, s, hub, probs, rule, state, risk, brain, alerts, sim, driver_missing):
    p = np.full((PH, PW, 3), 25, np.uint8)
    col = LEVEL_COL[alerts.level]
    cv2.rectangle(p, (0, 0), (PW, 44), col, -1)
    put(p, NAMES[alerts.level], 10, 30, 0.8, (0, 0, 0), 2)

    put(p, f"AI state: {CLASSES[state]}   (rules: {CLASSES[rule]})", 10, 66, 0.55)
    for i, c in enumerate(CLASSES):
        bar(p, 10, 90 + i * 22, 250, probs[i], LEVEL_COL[min(i + (i > 0), 3)] if i else GREEN, c[:8])
    bar(p, 10, 190, 250, risk, col, "RISK")
    put(p, f"{brain.name} | updates {brain.updates} | agree w/ rules {brain.agreement:.0%}", 10, 212, 0.42, (180, 180, 180))

    put(p, "DRIVER (camera)", 10, 236, 0.5, YELLOW)
    if f is None:
        put(p, "No face detected" + (f" ({driver_missing:.0f}s)" if driver_missing else ""), 10, 258, 0.5, RED)
    elif not f.calibrated:
        put(p, "Calibrating - look at camera, eyes open", 10, 258, 0.5, YELLOW)
    else:
        put(p, f"EAR {f.ear:.2f} ({f.ear_ratio:.0%})  MAR {f.mar:.2f}  PERCLOS {f.perclos:.0%}", 10, 258, 0.45)
        put(p, f"closure {f.max_closure:.1f}s  blinks {f.blink_rate:.0f}/min  yawns {f.yawns}", 10, 276, 0.45)
        put(p, f"nod {f.pitch_delta:+.0f}deg  sway {f.sway:.1f}  gaze jitter {f.gaze_jitter:.3f}", 10, 294, 0.45)
        if not f.quality_ok:
            put(p, "! " + f.quality_msg + " - face data ignored", 10, 312, 0.45, RED)

    put(p, "CABIN (sensors)", 10, 322, 0.5, YELLOW)
    w, h, y0 = 135, 46, 332
    tile(p, 10, y0, w, h, "Alcohol mg/L", f"{s.alcohol:.2f}", s.alcohol_hi)
    tile(p, 152, y0, w, h, "Smoke ppm", f"{s.smoke:.0f}", s.smoke_hi)
    tile(p, 294, y0, w, h, "Air CO2e ppm", f"{s.air:.0f}", s.air_hi)
    tile(p, 10, y0 + 54, w, h, "Temp C", f"{s.temp:.1f} ({s.temp_rate:+.1f}/m)", s.temp_hi)
    tile(p, 152, y0 + 54, w, h, "Humidity %", f"{s.hum:.0f}" + ("" if s.dht_ok else " DHT ERR"), not s.dht_ok)
    tile(p, 294, y0 + 54, w, h, "Impact g", f"{s.accel:.1f}", s.crash)
    tile(p, 10, y0 + 108, w, h, "Seatbelt", "FASTENED" if s.seatbelt else "OPEN", not s.seatbelt)
    tile(p, 152, y0 + 108, w, h, "Ignition", "LOCKED" if alerts.ignition_locked else "OK", alerts.ignition_locked)
    tile(p, 294, y0 + 108, w, h, "Hazard lights", "ON" if alerts.hazard_lights else "off", alerts.hazard_lights)

    put(p, "GSM console (SIM800L)", 10, 500, 0.5, YELLOW)
    for i, line in enumerate(list(alerts.gsm.console)[-4:]):
        put(p, line, 10, 518 + i * 15, 0.38, (190, 190, 190))
    src = f"sim:{sim.scenario}" if sim else "sheet/csv"
    put(p, f"{src} | {alerts.last_event} | " + ("SENSOR FAULT: " + "; ".join(s.faults) if s.faults else hub.error[:30]), 10, 590, 0.38, RED if s.faults else (160, 160, 160))
    if alerts.message:
        put(p, alerts.message, 10, 485, 0.55, RED, 2)
    return p


def main():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise SystemExit("Cannot open webcam - allow camera access for Terminal/VS Code in macOS settings.")
    analyzer, brain, alerts = DriverFaceAnalyzer(), OnlineBrain(), AlertManager()
    source = make_source()
    sim = source if isinstance(source, Simulator) else None
    hub = SensorHub(source); hub.start()
    x, rule, state, risk, probs = None, 0, 0, 0.0, brain.probs

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.resize(cv2.flip(frame, 1), (640, PH))
        f, frame = analyzer.process(frame)
        s = hub.latest
        missing = (time.time() - analyzer.no_face_since) if analyzer.no_face_since else 0.0

        if f and f.calibrated and f.quality_ok and s.valid:
            x = build_vector(f, s)
            rule = rule_label(f, s)
            probs = brain.predict(x)           # ML + neural network decision
            brain.learn(x, rule)               # continuous online update
            state = fuse(rule, probs)
            risk = float(1 - probs[0]) if state == 0 else max(float(1 - probs[0]), 0.6)
        elif s.valid and (s.smoke_hi or s.crash):   # cabin hazards work without a face
            state, risk = 3, 1.0
        elif f is None or not f.quality_ok:
            state = 0

        alerts.update(state, risk, s, missing)
        cv2.rectangle(frame, (0, 0), (640, 28), LEVEL_COL[alerts.level], -1)
        put(frame, f"{CLASSES[state]}  risk {risk:.0%}", 8, 20, 0.6, (0, 0, 0), 2)
        out = np.hstack([frame, draw_panel(f, s, hub, probs, rule, state, risk, brain, alerts, sim, missing)])
        cv2.imshow("Smart Driver Drowsiness & Cabin Safety", out)

        k = cv2.waitKey(1) & 0xFF
        if k == ord("q"):
            break
        if k == ord("c"):
            analyzer.reset()
        if sim and ord("1") <= k <= ord("5"):
            sim.set(Simulator.SCENARIOS[k - ord("1")])
        if x is not None and k in map(ord, "ndih"):
            brain.feedback(x, "ndih".index(chr(k)))

    hub.stop(); cap.release(); cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
