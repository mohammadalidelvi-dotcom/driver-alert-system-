"""data.py - feature definitions, synthetic session generator, real-data loader,
leak-free train/val/test splitting and sliding-window construction."""
import csv, os
import numpy as np
import config as C

FEATURES = ["ear_ratio", "perclos", "max_closure", "blink_rate", "yawns", "mar",
            "pitch_delta", "sway", "gaze_jitter",                    # 0-8  camera
            "alcohol/lim", "smoke/lim", "air/lim", "temp/lim", "temp_rate/lim"]   # 9-13 sensors
CAM, SENS, ALL = list(range(0, 9)), list(range(9, 14)), list(range(14))
HZ = 5                                                               # feature samples per second

#         ear   perc  maxc  blink yawn mar  pitch sway gaze  alc   smk   air   temp  trate   (mean, std)
SPEC = {
    0: ([1.0, .04, .2, 16, 0, .10, 0, 1.5, .02, .01, .08, .30, .60, 0.0],
        [.08, .03, .1, 5, .3, .05, 4, 1.0, .01, .01, .05, .10, .10, .3]),
    1: ([.75, .20, 1.0, 24, 1.5, .25, 10, 1.5, .02, .01, .08, .30, .60, 0.0],
        [.12, .10, .5, 8, 1, .20, 8, 1.0, .01, .01, .05, .10, .10, .3]),
    2: ([.88, .10, .6, 12, 0, .10, 3, 4.5, .05, 1.8, .08, .30, .60, 0.0],
        [.10, .07, .3, 6, .3, .05, 5, 2.0, .02, .8, .05, .10, .10, .3]),
    3: ([1.0, .04, .2, 16, 0, .10, 0, 1.5, .02, .01, 2.0, 1.0, .90, 1.5],
        [.08, .03, .1, 5, .3, .05, 4, 1.0, .01, .01, 1.2, .5, .20, 1.0]),
}


# ---------------------------------------------------------------- synthetic sessions
def synth_sessions(n_sessions=30, length=400, seed=0):
    """Time-series simulator (pipeline test only - use REAL recordings for your report).
    Features follow AR(1) noise around a class mean that glides between classes, each
    'subject' has personal offsets, and labels switch before the features fully follow,
    so transitions are genuinely ambiguous."""
    r = np.random.default_rng(seed)
    out = []
    for _ in range(n_sessions):
        scale = r.normal(1.0, 0.10, 14)                              # subject variation
        X, y, cls = np.zeros((length, 14)), np.zeros(length, int), 0
        m = np.array(SPEC[0][0]) * scale
        noise = np.zeros(14)
        t = 0
        while t < length:
            cls = 0 if t == 0 else int(r.choice(4, p=[.40, .25, .20, .15]))
            dur = int(r.integers(40, 110))
            mu, sd = np.array(SPEC[cls][0], float) * scale, np.array(SPEC[cls][1], float)
            if cls == 2 and r.random() < 0.5:
                mu[9] = 0.10                                         # camera-only impairment
            for _ in range(dur):
                if t >= length:
                    break
                m = m + (mu - m) / 8.0                               # gliding mean
                noise = 0.8 * noise + 0.6 * sd * r.normal(size=14)   # AR(1)
                x = m + noise
                x[[i for i in range(14) if i != 6]] = np.clip(x[[i for i in range(14) if i != 6]], 0, None)
                X[t], y[t] = x, cls
                t += 1
        out.append((X, y))
    return out


# ---------------------------------------------------------------- real data
def load_csv(path):
    """CSV columns: session, t, label, <FEATURES...>  ->  list of (X, y) per session."""
    by = {}
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            by.setdefault(row["session"], []).append(
                (int(row["label"]), [float(row[k]) for k in FEATURES]))
    return [(np.array([v for _, v in rows]), np.array([l for l, _ in rows])) for rows in by.values()]


# ---------------------------------------------------------------- splitting / windows
def split_sessions(sessions, T, seed=0):
    """Leak-free 60/20/20 split.
    >=5 sessions: whole sessions go to one split.   <5: each session is cut
    chronologically with a gap of T steps so no window overlaps another split."""
    if len(sessions) >= 5:
        idx = np.random.default_rng(seed).permutation(len(sessions))
        a, b = int(.6 * len(idx)), int(.8 * len(idx))
        pick = lambda ids: [sessions[i] for i in ids]
        return pick(idx[:a]), pick(idx[a:b]), pick(idx[b:])
    tr, va, te = [], [], []
    for X, y in sessions:
        n = len(X); a, b = int(.6 * n), int(.8 * n)
        tr.append((X[:a], y[:a])); va.append((X[a + T:b], y[a + T:b])); te.append((X[b + T:], y[b + T:]))
    return tr, va, te


def make_windows(segments, T, stride=1):
    Xs, ys = [], []
    for X, y in segments:
        for end in range(T - 1, len(X), stride):
            Xs.append(X[end - T + 1:end + 1]); ys.append(y[end])
    return np.array(Xs), np.array(ys)


def class_weights(y, k=4):
    cnt = np.bincount(y, minlength=k).astype(float)
    w = len(y) / (k * np.maximum(cnt, 1))
    return w / w.mean()


# ---------------------------------------------------------------- rule baseline on feature vectors
def rule_from_vector(x):
    """The hand-written rule engine expressed on the (raw) feature vector - baseline."""
    f = dict(zip(FEATURES, x))
    if f["smoke/lim"] >= 1 or (f["smoke/lim"] > .5 and f["temp_rate/lim"] > 1) or f["temp/lim"] > 1.22:
        return 3
    if f["alcohol/lim"] >= 1 or (f["sway"] > 4 and f["gaze_jitter"] > .05 and f["max_closure"] > .5):
        return 2
    if f["perclos"] > .15 or f["max_closure"] > 1.0 or f["yawns"] >= 2 or f["pitch_delta"] > 15 \
            or f["ear_ratio"] < .75:
        return 1
    return 0


# ---------------------------------------------------------------- export CSVs
def write_csv(sessions, ids, path):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["session", "t", "label"] + FEATURES)
        for sid, (X, y) in zip(ids, sessions):
            for i in range(len(X)):
                w.writerow([sid, f"{i / HZ:.1f}", int(y[i])] + [f"{v:.5f}" for v in X[i]])


if __name__ == "__main__":
    # python data.py   ->  data/synthetic_{sessions,train,val,test}.csv  (same split train.py uses, seed 0)
    sess = synth_sessions(30, 400, 0)
    ids = [f"syn{i:02d}" for i in range(len(sess))]
    idx = np.random.default_rng(0).permutation(len(sess))
    a, b = int(.6 * len(idx)), int(.8 * len(idx))
    here = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
    write_csv(sess, ids, f"{here}/synthetic_sessions.csv")
    for name, part in (("train", idx[:a]), ("val", idx[a:b]), ("test", idx[b:])):
        write_csv([sess[i] for i in part], [ids[i] for i in part], f"{here}/synthetic_{name}.csv")
        print(f"synthetic_{name}.csv: {len(part)} sessions")
