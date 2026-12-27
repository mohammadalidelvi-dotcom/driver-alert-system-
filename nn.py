"""nn.py - a small deep-learning library written from scratch in NumPy.

Layers (forward + hand-derived backward):  Dense, ReLU, Dropout, Flatten,
    Conv1D ('same' padding), GlobalAvgPool1D, GRU (full back-prop through time)
Loss:       softmax + cross-entropy (optional class weights)
Optimiser:  Adam with L2 weight decay and global-norm gradient clipping
Training:   mini-batches, learning-rate decay, early stopping on validation loss
Checking:   numerical gradient check for every layer type (see gradient_check)

Tensor shapes:  tabular (N, F)   sequences (N, T, F)   T = time steps
"""
import numpy as np


# ---------------------------------------------------------------- helpers
def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))


def softmax(z):
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def ce_loss(logits, y, class_w=None):
    """Mean (weighted) cross-entropy. Returns loss, dLoss/dlogits, probabilities."""
    p = softmax(logits)
    n = len(y)
    w = np.ones(n) if class_w is None else class_w[y]
    loss = -(w * np.log(p[np.arange(n), y] + 1e-12)).sum() / n
    g = p.copy()
    g[np.arange(n), y] -= 1.0
    return loss, g * (w[:, None] / n), p


# ---------------------------------------------------------------- layers
class Layer:
    p, g = None, None

    def __init__(self):
        self.p, self.g = {}, {}

    def _grads(self):
        self.g = {k: np.zeros_like(v) for k, v in self.p.items()}


class Dense(Layer):
    def __init__(self, n_in, n_out, rng):
        super().__init__()
        self.p = {"W": rng.normal(0, np.sqrt(2.0 / n_in), (n_in, n_out)), "b": np.zeros(n_out)}
        self._grads()

    def forward(self, x, train=True):
        self.x = x
        return x @ self.p["W"] + self.p["b"]

    def backward(self, g):
        self.g["W"][...] = self.x.T @ g
        self.g["b"][...] = g.sum(0)
        return g @ self.p["W"].T


class ReLU(Layer):
    def forward(self, x, train=True):
        self.m = x > 0
        return x * self.m

    def backward(self, g):
        return g * self.m


class Dropout(Layer):
    def __init__(self, rate, rng):
        super().__init__()
        self.rate, self.rng = rate, rng

    def forward(self, x, train=True):
        if not train or self.rate == 0:
            self.mask = None
            return x
        self.mask = (self.rng.random(x.shape) >= self.rate) / (1.0 - self.rate)   # inverted dropout
        return x * self.mask

    def backward(self, g):
        return g if self.mask is None else g * self.mask


class Flatten(Layer):
    def forward(self, x, train=True):
        self.shape = x.shape
        return x.reshape(len(x), -1)

    def backward(self, g):
        return g.reshape(self.shape)


class GlobalAvgPool1D(Layer):
    def forward(self, x, train=True):
        self.T = x.shape[1]
        return x.mean(axis=1)

    def backward(self, g):
        return np.repeat(g[:, None, :], self.T, axis=1) / self.T


class Conv1D(Layer):
    """y[n,t,:] = sum_i x_pad[n,t+i,:] @ W[i] + b   ('same' padding, odd kernel)."""
    def __init__(self, c_in, c_out, k, rng):
        super().__init__()
        self.k, self.pad = k, k // 2
        self.p = {"W": rng.normal(0, np.sqrt(2.0 / (k * c_in)), (k, c_in, c_out)),
                  "b": np.zeros(c_out)}
        self._grads()

    def forward(self, x, train=True):
        N, T, _ = x.shape
        self.xp = np.pad(x, ((0, 0), (self.pad, self.pad), (0, 0)))
        out = np.zeros((N, T, self.p["b"].shape[0]))
        for i in range(self.k):
            out += self.xp[:, i:i + T, :] @ self.p["W"][i]
        return out + self.p["b"]

    def backward(self, g):
        T = g.shape[1]
        dxp = np.zeros_like(self.xp)
        for i in range(self.k):
            self.g["W"][i] = np.einsum("ntc,nto->co", self.xp[:, i:i + T, :], g)
            dxp[:, i:i + T, :] += g @ self.p["W"][i].T
        self.g["b"][...] = g.sum(axis=(0, 1))
        return dxp[:, self.pad:self.pad + T, :]


class GRU(Layer):
    """Gated Recurrent Unit, returns the last hidden state. Full BPTT.
        z = s(x Wz + h Uz + bz)      r = s(x Wr + h Ur + br)
        n = tanh(x Wn + (r*h) Un + bn)      h' = (1-z)*n + z*h
    """
    def __init__(self, n_in, hidden, rng):
        super().__init__()
        H = hidden
        self.H = H
        self.p = {"Wx": rng.normal(0, np.sqrt(1.0 / n_in), (n_in, 3 * H)),
                  "Uzr": rng.normal(0, np.sqrt(1.0 / H), (H, 2 * H)),
                  "Un": rng.normal(0, np.sqrt(1.0 / H), (H, H)),
                  "b": np.zeros(3 * H)}
        self._grads()

    def forward(self, x, train=True):
        N, T, _ = x.shape
        H, P = self.H, self.p
        h = np.zeros((N, H))
        self.cache, self.xshape = [], x.shape
        for t in range(T):
            xt = x[:, t, :]
            a = xt @ P["Wx"] + P["b"]
            zr = sigmoid(a[:, :2 * H] + h @ P["Uzr"])
            z, r = zr[:, :H], zr[:, H:]
            rh = r * h
            n = np.tanh(a[:, 2 * H:] + rh @ P["Un"])
            self.cache.append((xt, h, z, r, n, rh))
            h = (1 - z) * n + z * h
        return h

    def backward(self, dh):
        H, P, G = self.H, self.p, self.g
        for k in G:
            G[k][...] = 0
        dx = np.zeros(self.xshape)
        for t in reversed(range(self.xshape[1])):
            xt, hp, z, r, n, rh = self.cache[t]
            dn, dz, dhp = dh * (1 - z), dh * (hp - n), dh * z
            dan = dn * (1 - n * n)
            G["Wx"][:, 2 * H:] += xt.T @ dan
            G["b"][2 * H:] += dan.sum(0)
            G["Un"] += rh.T @ dan
            drh = dan @ P["Un"].T
            dr = drh * hp
            dhp += drh * r
            dazr = np.concatenate([dz * z * (1 - z), dr * r * (1 - r)], axis=1)
            G["Wx"][:, :2 * H] += xt.T @ dazr
            G["b"][:2 * H] += dazr.sum(0)
            G["Uzr"] += hp.T @ dazr
            dhp += dazr @ P["Uzr"].T
            dx[:, t, :] = np.concatenate([dazr, dan], axis=1) @ P["Wx"].T
            dh = dhp
        return dx


# ---------------------------------------------------------------- model / optimiser
class Sequential:
    def __init__(self, layers):
        self.layers = layers

    def forward(self, x, train=False):
        for l in self.layers:
            x = l.forward(x, train)
        return x

    def backward(self, g):
        for l in reversed(self.layers):
            g = l.backward(g)

    def predict_proba(self, x):
        return softmax(self.forward(x, False))

    def state(self):
        return {f"L{i}.{k}": v.copy() for i, l in enumerate(self.layers) for k, v in l.p.items()}

    def load(self, d):
        for i, l in enumerate(self.layers):
            for k in l.p:
                l.p[k][...] = d[f"L{i}.{k}"]

    def n_params(self):
        return sum(v.size for l in self.layers for v in l.p.values())


class Adam:
    def __init__(self, model, lr=1e-3, wd=0.0, clip=5.0, b1=0.9, b2=0.999, eps=1e-8):
        self.m, self.lr, self.wd, self.clip = model, lr, wd, clip
        self.b1, self.b2, self.eps, self.t = b1, b2, eps, 0
        self.s = {(i, k): (np.zeros_like(v), np.zeros_like(v))
                  for i, l in enumerate(model.layers) for k, v in l.p.items()}

    def step(self):
        self.t += 1
        norm = np.sqrt(sum((g ** 2).sum() for l in self.m.layers for g in l.g.values()))
        scale = min(1.0, self.clip / (norm + 1e-12))                 # global-norm clipping
        for i, l in enumerate(self.m.layers):
            for k in l.p:
                g = l.g[k] * scale + (self.wd * l.p[k] if k in ("W", "Wx", "Uzr", "Un") else 0)
                m, v = self.s[(i, k)]
                m[...] = self.b1 * m + (1 - self.b1) * g
                v[...] = self.b2 * v + (1 - self.b2) * g * g
                mh, vh = m / (1 - self.b1 ** self.t), v / (1 - self.b2 ** self.t)
                l.p[k] -= self.lr * mh / (np.sqrt(vh) + self.eps)


def evaluate(model, X, y, class_w=None, bs=512):
    loss, correct = 0.0, 0
    for i in range(0, len(X), bs):
        lg = model.forward(X[i:i + bs], False)
        l, _, p = ce_loss(lg, y[i:i + bs], class_w)
        loss += l * len(lg)
        correct += (p.argmax(1) == y[i:i + bs]).sum()
    return loss / len(X), correct / len(X)


def fit(model, Xtr, ytr, Xva, yva, epochs=30, bs=64, lr=2e-3, wd=1e-4, lr_decay=0.95,
        class_w=None, patience=6, seed=0, verbose=True, tag=""):
    rng = np.random.default_rng(seed)
    opt = Adam(model, lr=lr, wd=wd)
    hist = {"train_loss": [], "val_loss": [], "val_acc": []}
    best, best_state, bad = np.inf, model.state(), 0
    for ep in range(epochs):
        idx, tl = rng.permutation(len(Xtr)), 0.0
        for i in range(0, len(idx), bs):
            b = idx[i:i + bs]
            loss, g, _ = ce_loss(model.forward(Xtr[b], True), ytr[b], class_w)
            model.backward(g)
            opt.step()
            tl += loss * len(b)
        vl, va = evaluate(model, Xva, yva, class_w)
        hist["train_loss"].append(tl / len(Xtr)); hist["val_loss"].append(vl); hist["val_acc"].append(va)
        if verbose:
            print(f"  {tag} epoch {ep + 1:2d}  train {tl / len(Xtr):.3f}  val {vl:.3f}  acc {va:.3f}", flush=True)
        if vl < best - 1e-4:
            best, best_state, bad = vl, model.state(), 0
        else:
            bad += 1
            if bad >= patience:
                break
        opt.lr *= lr_decay
    model.load(best_state)                                           # early stopping: restore best
    return hist


# ---------------------------------------------------------------- architectures
def build_model(arch, n_feat, T, n_classes=4, seed=0):
    r = np.random.default_rng(seed)
    if arch == "mlp":
        return Sequential([Flatten(), Dense(T * n_feat, 64, r), ReLU(), Dropout(0.3, r),
                           Dense(64, 32, r), ReLU(), Dense(32, n_classes, r)])
    if arch == "cnn":
        return Sequential([Conv1D(n_feat, 24, 5, r), ReLU(), Conv1D(24, 24, 5, r), ReLU(),
                           GlobalAvgPool1D(), Dropout(0.2, r), Dense(24, n_classes, r)])
    if arch == "gru":
        return Sequential([GRU(n_feat, 32, r), Dropout(0.2, r), Dense(32, n_classes, r)])
    raise ValueError(arch)


# ---------------------------------------------------------------- gradient check
def gradient_check(model, X, y, n_probe=6, eps=1e-5, seed=0):
    """Compare analytic back-prop gradients with central finite differences.
    Returns the worst relative error (should be < 1e-5 in float64)."""
    rng = np.random.default_rng(seed)
    loss, g, _ = ce_loss(model.forward(X, False), y)
    model.backward(g)
    worst = 0.0
    for l in model.layers:
        for k, arr in l.p.items():
            for _ in range(n_probe):
                ix = tuple(rng.integers(0, s) for s in arr.shape)
                old = arr[ix]
                arr[ix] = old + eps; lp = ce_loss(model.forward(X, False), y)[0]
                arr[ix] = old - eps; lm = ce_loss(model.forward(X, False), y)[0]
                arr[ix] = old
                num, ana = (lp - lm) / (2 * eps), l.g[k][ix]
                worst = max(worst, abs(num - ana) / max(1e-8, abs(num) + abs(ana)))
    return worst


if __name__ == "__main__":
    r = np.random.default_rng(1)
    Xs, y = r.normal(size=(6, 8, 5)), r.integers(0, 4, 6)
    for arch in ("mlp", "cnn", "gru"):
        print(f"gradient check {arch:4s}: worst relative error = {gradient_check(build_model(arch, 5, 8), Xs, y):.2e}")
