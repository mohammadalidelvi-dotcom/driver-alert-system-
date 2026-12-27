"""ml.py - decision engine: rule teacher + from-scratch temporal neural network.

The network (GRU / CNN / MLP, see nn.py - written from scratch in NumPy) looks at the last
T feature vectors (about 6 s) instead of a single frame. It is trained offline by train.py
and then keeps adapting while the app runs:
   - the rule engine acts as a weak teacher (every sample)
   - your keys n / d / i / h correct it (5x weight, immediate update)
   - a class-balanced replay buffer prevents forgetting
Final decision = safety rules OR network (rules can never be silenced by the model).
"""
import collections, os, random, time
import numpy as np
import config as C
from data import FEATURES
from nn import Adam, build_model, ce_loss, softmax

CLASSES = ["NORMAL", "DROWSY", "IMPAIRED", "HAZARD"]
L = C.LIMITS
HERE = os.path.dirname(os.path.abspath(__file__))


def build_vector(f, s):
    return np.array([f.ear_ratio, f.perclos, f.max_closure, f.blink_rate, f.yawns, f.mar,
                     f.pitch_delta, f.sway, f.gaze_jitter,
                     s.alcohol / L["alcohol"], s.smoke / L["smoke"], s.air / L["air"],
                     s.temp / L["temp"], s.temp_rate / L["temp_rate"]], dtype=float)


def rule_label(f, s):
    if s.smoke_hi or s.crash or (s.smoke > 0.5 * L["smoke"] and s.temp_rate > L["temp_rate"]) \
            or s.temp > L["temp"] + 10:
        return 3
    if s.alcohol_hi or (f.sway > 4.0 and f.gaze_jitter > 0.05 and f.avg_blink > 0.4):
        return 2
    if f.perclos > 0.15 or f.max_closure > 1.0 or f.yawns >= 2 or f.pitch_delta > 15 \
            or f.ear_ratio < 0.75:
        return 1
    return 0


class TemporalBrain:
    def __init__(self, path=None, hz=5, lr=5e-4):
        path = path or os.path.join(HERE, "models", "best.npz")
        if not os.path.exists(path):
            raise FileNotFoundError("No trained model. Run:  python train.py --synthetic")
        d = np.load(path)
        self.arch, self.T = str(d["arch"]), int(d["T"])
        self.cols, self.mean, self.std = d["cols"], d["mean"], d["std"]
        self.name = self.arch.upper() + " (from scratch)"
        self.model = build_model(self.arch, len(self.cols), self.T)
        self.model.load({k: d[k] for k in d.files if k.startswith("L")})
        self.opt = Adam(self.model, lr=lr, wd=1e-4)
        self.dt, self._last, self._ready = 1.0 / hz, 0.0, False
        self.win = collections.deque(maxlen=self.T)
        self.buf = {c: collections.deque(maxlen=300) for c in range(4)}
        self.probs = np.array([1.0, 0, 0, 0])
        self.updates, self._n = 0, 0
        self.agree = collections.deque(maxlen=300)

    # ---------------------------------------------------------------- inference
    def _window(self):
        w = list(self.win)
        w = [w[0]] * (self.T - len(w)) + w                           # pad at start
        return (np.array(w)[:, self.cols] - self.mean) / self.std

    def predict(self, x):
        now = time.time()
        if now - self._last >= self.dt:                              # sample features at HZ
            self._last, self._ready = now, True
            self.win.append(x)
            p = softmax(self.model.forward(self._window()[None], False))[0]
            self.probs = 0.5 * self.probs + 0.5 * p                  # temporal smoothing
        return self.probs

    # ---------------------------------------------------------------- online learning
    def learn(self, x, teacher_label, weight=1):
        if not self._ready:                                          # one sample per HZ tick
            return
        self._ready = False
        w = self._window()
        self.buf[teacher_label].extend([w] * weight)
        self.agree.append(int(np.argmax(self.probs) == teacher_label))
        self._n += 1
        if self._n % 25 == 0:                                        # every ~5 s
            self._finetune(1)

    def feedback(self, x, label):
        """Human correction (keys n/d/i/h): 5x weight + immediate update."""
        self.buf[label].extend([self._window()] * 5)
        self._finetune(3)

    def _finetune(self, steps):
        X, y = [], []
        for c, d in self.buf.items():
            for w in random.sample(list(d), min(len(d), 16)):
                X.append(w); y.append(c)
        if not X:
            return
        X, y = np.array(X), np.array(y)
        for _ in range(steps):
            _, g, _ = ce_loss(self.model.forward(X, True), y)
            self.model.backward(g)
            self.opt.step()
        self.updates += 1

    @property
    def agreement(self):
        return sum(self.agree) / len(self.agree) if self.agree else 1.0


OnlineBrain = TemporalBrain                                          # name used by main.py


def fuse(rule, probs, thr=0.6):
    """Safety rules win; otherwise accept a confident network detection."""
    if rule != 0:
        return rule
    k = int(np.argmax(probs))
    return k if probs[k] >= thr else 0
