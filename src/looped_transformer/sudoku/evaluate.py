"""Evaluation of trained Sudoku models: solve rate by difficulty, loops curve, beyond-singles set."""
import numpy as np
import torch

from .train import TRAIN_MAX_ROUNDS


@torch.no_grad()
def predict(model, puz, fixed_loops=None, adaptive=False, chunk=250):
    """Returns (boards, loops used). Givens are written back into the predicted boards."""
    preds, used = [], []
    for i in range(0, len(puz), chunk):
        x = torch.from_numpy(puz[i:i + chunk])
        if adaptive:
            p, u = model.solve(x)
        else:
            p = torch.where(x > 0, x, model(x, n_loops=fixed_loops or 1).argmax(-1) + 1)
            u = torch.full((len(x),), fixed_loops or 1)
        preds.append(p.numpy())
        used.append(u.numpy())
    return np.concatenate(preds), np.concatenate(used)


def solved(pred, puz, sol):
    """Every empty cell right. (Givens are known, so predict() writes them back; the training loss
    only covers empty cells, so the model is never asked to copy them.)"""
    return (pred == sol).all(1)


def evaluate(models, test_set, beyond_set):
    """models: {"Dense-8": m, "Dense-16": m, "Looped": m}. Returns the results dict
    (by_rounds, loops_curve_10plus, beyond) and prints a summary."""
    results = {}
    puz, sol, rounds = test_set
    looped = models["Looped"]
    evals = {
        "Dense-8": predict(models["Dense-8"], puz),
        "Dense-16": predict(models["Dense-16"], puz),
        "Looped @8 loops": predict(looped, puz, fixed_loops=8),
        "Looped @16 loops": predict(looped, puz, fixed_loops=16),
        "Looped (adaptive)": predict(looped, puz, adaptive=True),
    }
    by_rounds = {}
    for name, (pred, used) in evals.items():
        ok = solved(pred, puz, sol)
        by_rounds[name] = {}
        for r in range(1, rounds.max() + 1):
            sel = rounds == r
            if sel.sum() >= 20:
                by_rounds[name][r] = {"solved": float(ok[sel].mean()), "n": int(sel.sum()),
                                      "loops": float(used[sel].mean())}
        easy, hard = rounds <= TRAIN_MAX_ROUNDS, rounds > TRAIN_MAX_ROUNDS
        print(f"  {name:18s} trained-range (<= {TRAIN_MAX_ROUNDS} rounds) {ok[easy].mean():6.1%}   "
              f"harder (8-16 rounds) {ok[hard].mean():6.1%}   avg loops {used.mean():5.1f}", flush=True)
    results["by_rounds"] = by_rounds

    # Test-time compute: more loops, same weights
    curve = {}
    hard = rounds >= 10
    for L in (4, 8, 12, 16, 24, 32, 48, 64):
        pred, _ = predict(looped, puz[hard], fixed_loops=L)
        curve[L] = float(solved(pred, puz[hard], sol[hard]).mean())
        print(f"  Looped @{L:2d} loops on 10+ round puzzles: {curve[L]:.1%}", flush=True)
    results["loops_curve_10plus"] = curve

    # Beyond singles
    bp, bs, _ = beyond_set
    results["beyond"] = {}
    for name, model, kw in [("Dense-8", models["Dense-8"], {}), ("Dense-16", models["Dense-16"], {}),
                            ("Looped (adaptive)", looped, {"adaptive": True})]:
        pred, used = predict(model, bp, **kw)
        ok = solved(pred, bp, bs)
        cell_acc = float((pred == bs)[bp == 0].mean())
        results["beyond"][name] = {"solved": float(ok.mean()), "cell_acc": cell_acc}
        print(f"  beyond-singles {name:18s} solved {ok.mean():6.1%}   empty-cell accuracy {cell_acc:.1%}", flush=True)
    return results
