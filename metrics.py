"""metrics.py - evaluation metrics written from scratch (no sklearn)."""
import numpy as np

NAMES = ["NORMAL", "DROWSY", "IMPAIRED", "HAZARD"]


def confusion_matrix(y, p, k=4):
    m = np.zeros((k, k), int)
    for a, b in zip(y, p):
        m[a, b] += 1
    return m                                        # rows = true, cols = predicted


def prf(cm):
    tp = np.diag(cm).astype(float)
    prec = tp / np.maximum(cm.sum(0), 1)
    rec = tp / np.maximum(cm.sum(1), 1)
    f1 = 2 * prec * rec / np.maximum(prec + rec, 1e-12)
    return prec, rec, f1


def auc_binary(score, pos):
    """ROC-AUC via the rank-sum (Mann-Whitney U) identity."""
    n_pos, n_neg = pos.sum(), (~pos).sum()
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(score)
    ranks = np.empty(len(score))
    ranks[order] = np.arange(1, len(score) + 1)
    for v in np.unique(score):                      # average ranks for ties
        m = score == v
        if m.sum() > 1:
            ranks[m] = ranks[m].mean()
    return (ranks[pos].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)


def roc_curve(score, pos):
    o = np.argsort(-score)
    tp = np.cumsum(pos[o]); fp = np.cumsum(~pos[o])
    return np.r_[0, fp / max(fp[-1], 1)], np.r_[0, tp / max(tp[-1], 1)]


def report(y, probs):
    pred = probs.argmax(1)
    cm = confusion_matrix(y, pred, probs.shape[1])
    prec, rec, f1 = prf(cm)
    auc = [auc_binary(probs[:, c], y == c) for c in range(probs.shape[1])]
    return dict(accuracy=float((pred == y).mean()), macro_f1=float(f1.mean()),
                precision=prec.tolist(), recall=rec.tolist(), f1=f1.tolist(),
                auc=[float(a) for a in auc], confusion=cm.tolist())
