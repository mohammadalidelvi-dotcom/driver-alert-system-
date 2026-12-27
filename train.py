"""train.py - train, compare and evaluate the from-scratch networks.

  python train.py --synthetic            # pipeline test on simulated sessions
  python train.py --data data/real_sessions.csv      # YOUR recordings (use this for the report)
  python train.py --synthetic --fast     # quick smoke run

Trains MLP (flattened window), 1D-CNN and GRU on the same leak-free split, compares them with the
rule-engine baseline, runs a camera-only / sensors-only / both ablation on the best model and
writes results/ (summary.md, results.json, confusion matrices, ROC and training curves).
"""
import argparse, json, os, time
import numpy as np
import data as D
import metrics as M
from nn import build_model, fit, softmax

HERE = os.path.dirname(os.path.abspath(__file__))


def prepare(sessions, T, cols, stride, seed):
    tr, va, te = D.split_sessions(sessions, T, seed)
    Xtr, ytr = D.make_windows(tr, T, stride)
    Xva, yva = D.make_windows(va, T, stride)
    Xte, yte = D.make_windows(te, T, 1)
    flat = np.concatenate([X for X, _ in tr])[:, cols]
    mean, std = flat.mean(0), flat.std(0) + 1e-6                     # z-score from TRAIN only
    norm = lambda X: (X[:, :, cols] - mean) / std
    return (norm(Xtr), ytr), (norm(Xva), yva), (norm(Xte), yte), (Xte, mean, std)


def run_model(arch, cols, sessions, T, epochs, stride, seed, verbose=True):
    (Xtr, ytr), (Xva, yva), (Xte, yte), (Xraw, mean, std) = prepare(sessions, T, cols, stride, seed)
    model = build_model(arch, len(cols), T, seed=seed)
    t0 = time.time()
    hist = fit(model, Xtr, ytr, Xva, yva, epochs=epochs, class_w=D.class_weights(ytr),
               seed=seed, verbose=verbose, tag=arch.upper())
    t_train = time.time() - t0
    t0 = time.time()
    probs = model.predict_proba(Xte)
    ms = (time.time() - t0) / len(Xte) * 1000
    rep = M.report(yte, probs)
    rep.update(params=model.n_params(), train_s=round(t_train, 1), ms_per_window=round(ms, 3),
               n_train=len(Xtr), n_val=len(Xva), n_test=len(Xte), epochs_run=len(hist["val_loss"]))
    vf1 = M.report(yva, model.predict_proba(Xva))["macro_f1"]
    return model, hist, rep, probs, yte, (mean, std), vf1, Xraw


def save(model, arch, cols, T, mean, std, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.savez(path, arch=arch, T=T, cols=np.array(cols), mean=mean, std=std, **model.state())


def plots(res, hists, cms, rocs, out):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed - skipping figures (pip install matplotlib)")
        return
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    for n, h in hists.items():
        ax[0].plot(h["train_loss"], label=f"{n} train"); ax[1].plot(h["val_loss"], label=f"{n} val")
    for a, t in zip(ax, ("Training loss", "Validation loss")):
        a.set_title(t); a.set_xlabel("epoch"); a.legend(); a.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(f"{out}/training_curves.png", dpi=150); plt.close(fig)
    for n, cm in cms.items():
        cm = np.array(cm); fig, a = plt.subplots(figsize=(4.4, 4))
        a.imshow(cm, cmap="Blues")
        for i in range(4):
            for j in range(4):
                a.text(j, i, cm[i, j], ha="center", va="center", color="white" if cm[i, j] > cm.max() / 2 else "black")
        a.set_xticks(range(4)); a.set_yticks(range(4))
        a.set_xticklabels(M.NAMES, rotation=45, ha="right"); a.set_yticklabels(M.NAMES)
        a.set_xlabel("predicted"); a.set_ylabel("true"); a.set_title(n)
        fig.tight_layout(); fig.savefig(f"{out}/confusion_{n}.png", dpi=150); plt.close(fig)
    best = res["best_model"]
    fig, a = plt.subplots(figsize=(4.6, 4))
    for c, (fpr, tpr) in rocs.items():
        a.plot(fpr, tpr, label=f"{M.NAMES[c]} (AUC {res['models'][best]['auc'][c]:.2f})")
    a.plot([0, 1], [0, 1], "k--", lw=.8); a.set_xlabel("false positive rate"); a.set_ylabel("true positive rate")
    a.set_title(f"ROC (one-vs-rest) - {best}"); a.legend(fontsize=8); a.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(f"{out}/roc_{best}.png", dpi=150); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=""); ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--T", type=int, default=30); ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--stride", type=int, default=2); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--fast", action="store_true")
    ap.add_argument("--models", default=os.path.join(HERE, "models"))
    ap.add_argument("--results", default=os.path.join(HERE, "results"))
    a = ap.parse_args()
    if a.fast:
        a.epochs = min(a.epochs, 6)
    os.makedirs(a.results, exist_ok=True)

    if a.data:
        sessions = D.load_csv(a.data); src = f"recordings from file: {a.data}"
    else:
        sessions = D.synth_sessions(12 if a.fast else 30, 300 if a.fast else 400, a.seed)
        src = "SYNTHETIC sessions (pipeline test only)"
    print(f"data: {src} | {len(sessions)} sessions, {sum(len(X) for X, _ in sessions)} samples at {D.HZ} Hz")

    res = dict(source=src, T=a.T, models={}, ablation={})
    hists, cms, probs_all, vf1 = {}, {}, {}, {}
    for arch in ("mlp", "cnn", "gru"):
        model, hist, rep, probs, yte, (mean, std), v, Xraw = run_model(arch, D.ALL, sessions, a.T, a.epochs, a.stride, a.seed)
        name = arch.upper(); res["models"][name] = rep; hists[name] = hist; cms[name] = rep["confusion"]
        probs_all[name], vf1[name] = probs, v
        save(model, arch, D.ALL, a.T, mean, std, os.path.join(a.models, f"{arch}.npz"))
        print(f"  -> {name}: test acc {rep['accuracy']:.3f}  macro-F1 {rep['macro_f1']:.3f}  ({rep['params']} params)")

    base = np.array([D.rule_from_vector(w[-1]) for w in Xraw])
    onehot = np.eye(4)[base]
    res["models"]["RULES"] = M.report(yte, onehot * 0.97 + 0.01)
    res["models"]["RULES"].update(params=0)
    cms["RULES"] = res["models"]["RULES"]["confusion"]

    best = max(vf1, key=vf1.get)                                     # choose by VALIDATION F1
    res["best_model"] = best
    print(f"best on validation: {best}")
    for tag, cols in (("camera only", D.CAM), ("sensors only", D.SENS), ("camera + sensors", D.ALL)):
        if tag == "camera + sensors":
            res["ablation"][tag] = {k: res["models"][best][k] for k in ("accuracy", "macro_f1")}
            continue
        _, _, rep, *_ = run_model(best.lower(), cols, sessions, a.T, a.epochs, a.stride, a.seed, verbose=False)
        res["ablation"][tag] = {k: rep[k] for k in ("accuracy", "macro_f1")}
        print(f"  ablation {tag}: acc {rep['accuracy']:.3f}  macro-F1 {rep['macro_f1']:.3f}")

    # the shipped model for main.py is the best one on validation
    src_npz = os.path.join(a.models, f"{best.lower()}.npz")
    import shutil; shutil.copy(src_npz, os.path.join(a.models, "best.npz"))

    pb = probs_all[best]
    rocs = {c: M.roc_curve(pb[:, c], yte == c) for c in range(4)}
    json.dump(res, open(f"{a.results}/results.json", "w"), indent=1)
    L = [f"# Results\n\nData: {src}\n\nWindow: {a.T} steps ({a.T / D.HZ:.0f} s at {D.HZ} Hz). "
         f"Test windows: {res['models']['GRU']['n_test']}\n",
         "| Model | Params | Accuracy | Macro-F1 | AUC (N/D/I/H) | ms/window |", "|---|---|---|---|---|---|"]
    for n, r in res["models"].items():
        auc = "/".join(f"{x:.2f}" for x in r["auc"])
        L.append(f"| {n} | {r['params']} | {r['accuracy']:.3f} | {r['macro_f1']:.3f} | {auc} | {r.get('ms_per_window', '-')} |")
    L += [f"\nBest model on validation: **{best}**\n", "## Ablation\n", "| Inputs | Accuracy | Macro-F1 |", "|---|---|---|"]
    L += [f"| {k} | {v['accuracy']:.3f} | {v['macro_f1']:.3f} |" for k, v in res["ablation"].items()]
    open(f"{a.results}/summary.md", "w").write("\n".join(L) + "\n")
    plots(res, hists, cms, rocs, a.results)
    print("\n" + "\n".join(L))


if __name__ == "__main__":
    main()
