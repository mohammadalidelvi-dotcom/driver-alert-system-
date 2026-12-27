"""vision.py - webcam frame -> face landmarks -> fatigue / impairment features.

Decoding:   BGR frame -> RGB -> MediaPipe FaceLandmarker (478 landmarks, incl. irises)
Analysing:  EAR (eyes), MAR (mouth), PERCLOS, blink stats, yawns,
            head pose (solvePnP), head sway, gaze jitter
Expression: drowsiness cues  = long closures, high PERCLOS, yawns, head nod
            impairment cues  = slow droopy blinks, head sway, unstable gaze
(Camera-based "drunkenness" is only a behavioural proxy, not a breathalyser.)
"""
import collections, os, time, urllib.request
from dataclasses import dataclass
import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision
import config as C

MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "face_landmarker.task")
MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/face_landmarker/"
             "face_landmarker/float16/1/face_landmarker.task")


def ensure_model():
    """Download the face landmark model once (about 4 MB)."""
    if not os.path.exists(MODEL_PATH):
        print("Downloading face_landmarker.task ...")
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
    return MODEL_PATH

L_EYE = [362, 385, 387, 263, 373, 380]
R_EYE = [33, 160, 158, 133, 153, 144]
MOUTH = [78, 308, 82, 87, 13, 14, 312, 317]
POSE_IDS = [1, 152, 33, 263, 61, 291]            # nose, chin, eye-L, eye-R, mouth-L, mouth-R
MODEL_3D = np.array([(0, 0, 0), (0, -330, -65), (-225, 170, -135),
                     (225, 170, -135), (-150, -150, -125), (150, -150, -125)], dtype=np.float64)


def _d(a, b):
    return float(np.linalg.norm(a - b))


def eye_aspect_ratio(p):
    return (_d(p[1], p[5]) + _d(p[2], p[4])) / (2.0 * _d(p[0], p[3]) + 1e-6)


def mouth_aspect_ratio(p):
    return (_d(p[2], p[3]) + _d(p[4], p[5]) + _d(p[6], p[7])) / (2.0 * _d(p[0], p[1]) + 1e-6)


@dataclass
class FaceFeatures:
    ear: float = 0.0
    ear_ratio: float = 1.0       # EAR / personal open-eye baseline
    mar: float = 0.0
    perclos: float = 0.0         # fraction of time eyes closed (window)
    max_closure: float = 0.0     # longest eye closure in last 30 s (s)
    blink_rate: float = 15.0     # blinks / minute
    avg_blink: float = 0.15      # mean blink duration (s)
    yawns: int = 0               # yawns in last 60 s
    pitch_delta: float = 0.0     # head nod vs baseline (deg)
    yaw: float = 0.0
    sway: float = 0.0            # head sway (deg std over 5 s)
    gaze_jitter: float = 0.0
    calibrated: bool = False
    eyes_closed: bool = False
    quality_ok: bool = True      # lighting / face size / head angle acceptable
    quality_msg: str = ""


class DriverFaceAnalyzer:
    def __init__(self):
        opts = mp_vision.FaceLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=ensure_model()),
            running_mode=mp_vision.RunningMode.VIDEO, num_faces=1,
            min_face_detection_confidence=0.5, min_tracking_confidence=0.5)
        self.lm = mp_vision.FaceLandmarker.create_from_options(opts)
        self._t0, self._last_ts = None, 0
        self.no_face_since = None
        self.reset()

    def reset(self):
        self.calibrated, self.cal_start, self._cal = False, None, []
        self.base_ear, self.base_pitch = 0.3, 0.0
        self.samples = collections.deque()      # (t, closed)
        self.blinks = collections.deque()       # (t, duration)
        self.yawn_t = collections.deque()
        self.pose_hist = collections.deque()    # (t, yaw, roll)
        self.gaze_hist = collections.deque()    # (t, gaze)
        self.closed_since = self.yawn_since = None

    # ------------------------------------------------------------------
    def _head_pose(self, pts, w, h):
        img = pts[POSE_IDS].astype(np.float64)
        cam = np.array([[w, 0, w / 2], [0, w, h / 2], [0, 0, 1]], dtype=np.float64)
        ok, rvec, _ = cv2.solvePnP(MODEL_3D, img, cam, np.zeros((4, 1)),
                                   flags=cv2.SOLVEPNP_ITERATIVE)
        if not ok:
            return 0.0, 0.0, 0.0
        ang = cv2.RQDecomp3x3(cv2.Rodrigues(rvec)[0])[0]
        pitch, yaw, roll = float(ang[0]), float(ang[1]), float(ang[2])
        pitch = pitch - 180 if pitch > 90 else pitch + 180 if pitch < -90 else pitch
        return pitch, yaw, roll

    @staticmethod
    def _gaze(pts):
        out = []
        for iris, a, b in ((468, 33, 133), (473, 362, 263)):
            width = pts[b][0] - pts[a][0]
            if abs(width) > 1e-3:
                out.append((pts[iris][0] - pts[a][0]) / width)
        return float(np.mean(out)) if out else 0.5

    # ------------------------------------------------------------------
    def process(self, frame, now=None):
        """Returns (FaceFeatures or None, annotated frame).
        `now` = timestamp in seconds; pass the video time when analysing a video file."""
        h, w = frame.shape[:2]
        now = time.time() if now is None else now
        if self._t0 is None:
            self._t0 = now
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)                       # decode frame
        ts = max(int((now - self._t0) * 1000), self._last_ts + 1)          # must increase
        self._last_ts = ts
        res = self.lm.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), ts)
        if not res.face_landmarks:
            self.no_face_since = self.no_face_since or now
            return None, frame
        self.no_face_since = None
        lm = res.face_landmarks[0]
        pts = np.array([(p.x * w, p.y * h) for p in lm])

        ear = (eye_aspect_ratio(pts[L_EYE]) + eye_aspect_ratio(pts[R_EYE])) / 2
        mar = mouth_aspect_ratio(pts[MOUTH])
        pitch, yaw, roll = self._head_pose(pts, w, h)
        gaze = self._gaze(pts)
        self._draw(frame, pts)

        # ---------- data-quality gate (bad input -> unreliable features)
        bright = float(np.mean(cv2.mean(frame)[:3]))
        face_w = float((pts[:, 0].max() - pts[:, 0].min()) / w)
        qmsg = ("LOW LIGHT" if bright < 50 else "TOO BRIGHT" if bright > 215 else
                "FACE TOO SMALL" if face_w < 0.15 else "HEAD TURNED AWAY" if abs(yaw) > 45 else "")

        # ---------- calibration: learn this driver's open-eye EAR / neutral pose
        if not self.calibrated:
            self.cal_start = self.cal_start or now
            self._cal.append((ear, pitch))
            if now - self.cal_start >= C.CAL_SECONDS and len(self._cal) > 20:
                a = np.array(self._cal)
                self.base_ear = float(np.percentile(a[:, 0], 80))
                self.base_pitch = float(np.median(a[:, 1]))
                if self.base_ear < 0.12:                       # eyes closed / bad tracking: redo
                    self._cal, self.cal_start = [], None
                    return FaceFeatures(ear=ear, mar=mar, calibrated=False, quality_ok=False,
                                        quality_msg="KEEP EYES OPEN TO CALIBRATE"), frame
                self.calibrated = True
            return FaceFeatures(ear=ear, mar=mar, calibrated=False), frame

        ratio = ear / self.base_ear
        closed = ratio < C.CLOSED_RATIO

        # ---------- eye closure / blink tracking
        if closed and self.closed_since is None:
            self.closed_since = now
        elif not closed and self.closed_since is not None:
            dur = now - self.closed_since
            if 0.05 <= dur < 3.0:
                self.blinks.append((now, dur))
            self.closed_since = None
        cur_closure = now - self.closed_since if self.closed_since else 0.0

        self.samples.append((now, closed))
        while self.samples and now - self.samples[0][0] > C.PERCLOS_WINDOW:
            self.samples.popleft()
        while self.blinks and now - self.blinks[0][0] > 60:
            self.blinks.popleft()
        perclos = sum(c for _, c in self.samples) / max(len(self.samples), 1)
        recent = [d for t, d in self.blinks if now - t < 30]
        max_closure = max(recent + [cur_closure])
        elapsed = min(60.0, now - (self.cal_start + C.CAL_SECONDS))
        blink_rate = len(self.blinks) / max(elapsed, 10.0) * 60
        avg_blink = float(np.mean([d for _, d in self.blinks])) if self.blinks else 0.15

        # ---------- yawn = mouth wide open > 1 s
        if mar > C.YAWN_MAR:
            self.yawn_since = self.yawn_since or now
            if now - self.yawn_since > 1.0:
                if not self.yawn_t or now - self.yawn_t[-1] > 4:
                    self.yawn_t.append(now)
        else:
            self.yawn_since = None
        while self.yawn_t and now - self.yawn_t[0] > 60:
            self.yawn_t.popleft()

        # ---------- head sway and gaze jitter
        self.pose_hist.append((now, yaw, roll))
        self.gaze_hist.append((now, gaze))
        while self.pose_hist and now - self.pose_hist[0][0] > 5:
            self.pose_hist.popleft()
        while self.gaze_hist and now - self.gaze_hist[0][0] > 3:
            self.gaze_hist.popleft()
        ph = np.array([(y, r) for _, y, r in self.pose_hist])
        sway = float(np.sqrt(ph[:, 0].var() + ph[:, 1].var())) if len(ph) > 5 else 0.0
        gj = float(np.std([g for _, g in self.gaze_hist])) if len(self.gaze_hist) > 5 else 0.0

        return FaceFeatures(
            ear=ear, ear_ratio=ratio, mar=mar, perclos=perclos, max_closure=max_closure,
            blink_rate=blink_rate, avg_blink=avg_blink, yawns=len(self.yawn_t),
            pitch_delta=pitch - self.base_pitch, yaw=yaw, sway=sway, gaze_jitter=gj,
            calibrated=True, eyes_closed=closed,
            quality_ok=(qmsg == ""), quality_msg=qmsg), frame

    @staticmethod
    def _draw(frame, pts):
        for ids, col in ((L_EYE, (0, 255, 0)), (R_EYE, (0, 255, 0)), (MOUTH[:2] + MOUTH[2:], (255, 200, 0))):
            cv2.polylines(frame, [pts[ids].astype(np.int32)], True, col, 1)
