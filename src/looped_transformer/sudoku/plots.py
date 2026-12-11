"""
Figures for the Sudoku experiment (run `python -m looped_transformer.sudoku.experiment` first: it
writes results.json, the checkpoints and testsets.npz).

  sudoku_results.png : solve rate by difficulty, solve rate vs loops, loops used vs difficulty
  sudoku_solving.png : one hard unseen puzzle, the looped model's board after 2, 8, 16, ... loops

Run from the repository root:  python -m looped_transformer.sudoku.plots
"""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from . import data as S
from .model import load_model
from .train import load_testsets

TEAL, CORAL, NAVY, GREY, GOLD = "#0E9AA7", "#E76F51", "#16193A", "#9AA0B4", "#E9C46A"
STYLE = {"font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"], "font.size": 11}


def plot_results(R, out_path):
    """Three panels from results.json: by difficulty, loops curve, adaptive loops used."""
    tmax = R["train_max_rounds"]
    fig, axs = plt.subplots(1, 3, figsize=(17, 4.8), dpi=130)

    # A: solve rate by rounds of deduction needed
    ax = axs[0]
    styles = {"Dense-8": (GREY, "--", "s"), "Dense-16": (NAVY, "--", "s"),
              "Looped @8 loops": (GOLD, ":", "o"), "Looped @16 loops": (CORAL, ":", "o"),
              "Looped (adaptive)": (TEAL, "-", "o")}
    for name, (c, ls, mk) in styles.items():
        d = R["by_rounds"][name]
        xs = sorted(int(k) for k in d)
        ax.plot(xs, [100 * d[str(x)]["solved"] for x in xs], ls, marker=mk, color=c, lw=2.2, ms=5, label=name)
    ax.axvspan(0.5, tmax + 0.5, color=TEAL, alpha=0.07)
    ax.text(tmax / 2 + 0.5, 4, "training range", ha="center", color=TEAL, fontsize=10)
    ax.set_xlabel("rounds of deduction the puzzle needs")
    ax.set_ylabel("puzzles fully solved (%)")
    ax.set_xticks(range(1, 18, 2))
    ax.set_title("A.  Harder puzzles than any seen in training", loc="left", fontweight="bold")
    ax.set_ylim(-2, 104)
    ax.legend(fontsize=9, loc="lower left", bbox_to_anchor=(0.0, 0.12), frameon=False)
    ax.grid(alpha=0.25)

    # B: test-time compute
    ax = axs[1]
    curve = R["loops_curve_10plus"]
    Ls = sorted(int(k) for k in curve)
    ax.plot(Ls, [100 * curve[str(L)] for L in Ls], "-o", color=TEAL, lw=2.5)
    for L in Ls:
        ax.annotate(f"{100 * curve[str(L)]:.0f}%", (L, 100 * curve[str(L)]), textcoords="offset points",
                    xytext=(0, 8), ha="center", fontsize=9)
    ax.set_xscale("log", base=2)
    ax.set_xticks(Ls)
    ax.set_xticklabels([str(L) for L in Ls])
    ax.set_xlabel("loops run at test time (same weights)")
    ax.set_ylabel("solved (%), puzzles needing 10+ rounds")
    ax.set_title("B.  More loops, more solved", loc="left", fontweight="bold")
    ax.set_ylim(-2, 108)
    ax.grid(alpha=0.25)

    # C: adaptive loops used vs difficulty
    ax = axs[2]
    d = R["by_rounds"]["Looped (adaptive)"]
    xs = sorted(int(k) for k in d)
    ax.bar(xs, [d[str(x)]["loops"] for x in xs], color=TEAL, alpha=0.85)
    ax.set_xlabel("rounds of deduction the puzzle needs")
    ax.set_ylabel("loops used before the answer settles")
    ax.set_xticks(range(1, 18, 2))
    ax.set_title("C.  It thinks longer on harder puzzles", loc="left", fontweight="bold")
    ax.grid(alpha=0.25, axis="y")

    fig.suptitle(f"Sudoku: one 50K-parameter looped block vs. 8 and 16 stacked blocks "
                 f"(all trained only on 1-{tmax} round puzzles)", fontsize=13, y=1.02)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved {out_path}")


def _board(ax, title):
    ax.set_xlim(0, 9)
    ax.set_ylim(9, 0)
    ax.set_aspect("equal")
    ax.axis("off")
    for k in range(10):
        lw = 2.2 if k % 3 == 0 else 0.5
        ax.plot([0, 9], [k, k], color=NAVY, lw=lw)
        ax.plot([k, k], [0, 9], color=NAVY, lw=lw)
    ax.set_title(title, fontsize=11)


def plot_solving(model, test_set, out_path):
    """Snapshots of the looped model's board on the hardest test puzzle it solves."""
    puz, sol, rounds = test_set
    pick = None
    for i in np.argsort(-rounds):                      # hardest first; take one it solves
        p, _ = model.solve(torch.from_numpy(puz[i:i + 1]))
        if (p.numpy()[0] == sol[i]).all():
            pick = i
            break
    if pick is None:
        raise RuntimeError("the looped model solves none of the test puzzles; nothing to plot")
    x = torch.from_numpy(puz[pick:pick + 1])
    _, used = model.solve(x)
    used = int(used[0])
    with torch.no_grad():
        outs = model(x, n_loops=used, return_all=True)
    p0, s0, r0 = puz[pick], sol[pick], int(rounds[pick])
    _, _, when = S.singles_rounds(list(p0))
    snaps = sorted({2, 8, 16, 32, 48, 64, used})
    snaps = [L for L in snaps if L <= used]

    fig, axs = plt.subplots(1, len(snaps) + 1, figsize=(3.3 * (len(snaps) + 1), 3.9), dpi=130)
    for ax, L in zip(axs, snaps):
        pred = outs[L - 1][0].argmax(-1).numpy() + 1
        right = int(((pred == s0) & (p0 == 0)).sum())
        _board(ax, f"after {L} loops\n{right}/{int((p0 == 0).sum())} empty cells right")
        for i in range(81):
            r, c = divmod(i, 9)
            if p0[i]:
                ax.text(c + 0.5, r + 0.55, str(p0[i]), ha="center", va="center", fontsize=11, color=NAVY, fontweight="bold")
            else:
                ok = pred[i] == s0[i]
                ax.add_patch(plt.Rectangle((c, r), 1, 1, color=TEAL if ok else CORAL, alpha=0.22, lw=0))
                ax.text(c + 0.5, r + 0.55, str(pred[i]), ha="center", va="center", fontsize=10,
                        color=TEAL if ok else CORAL)

    ax = axs[-1]
    _board(ax, f"reference: round in which\neach cell is forced ({r0} rounds)")
    cm = plt.get_cmap("viridis")
    for i in range(81):
        r, c = divmod(i, 9)
        if p0[i]:
            ax.text(c + 0.5, r + 0.55, str(p0[i]), ha="center", va="center", fontsize=11, color=NAVY, fontweight="bold")
        else:
            ax.add_patch(plt.Rectangle((c, r), 1, 1, color=cm(when[i] / r0), alpha=0.55, lw=0))
            ax.text(c + 0.5, r + 0.55, str(when[i]), ha="center", va="center", fontsize=9, color="white")

    fig.suptitle(f"An unseen puzzle needing {r0} rounds ({int((p0 > 0).sum())} givens). "
                 f"Bold = given, teal = right, coral = wrong. The model settles after {used} loops.",
                 fontsize=12, y=1.03)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved {out_path}")


def main(argv=None):
    ap = argparse.ArgumentParser(description="Draw the Sudoku figures from saved results and the looped model.")
    ap.add_argument("--checkpoint-dir", type=Path, default=Path("checkpoints/sudoku"))
    ap.add_argument("--data-dir", type=Path, default=Path("data/sudoku"))
    ap.add_argument("--results-dir", type=Path, default=Path("results/sudoku"))
    args = ap.parse_args(argv)

    plt.rcParams.update(STYLE)
    fig_dir = args.results_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    with open(args.results_dir / "results.json") as f:
        R = json.load(f)
    plot_results(R, fig_dir / "sudoku_results.png")

    model = load_model(args.checkpoint_dir / "looped.pt", n_unique=1)
    test_set, _ = load_testsets(args.data_dir / "testsets.npz")
    plot_solving(model, test_set, fig_dir / "sudoku_solving.png")


if __name__ == "__main__":
    main()
