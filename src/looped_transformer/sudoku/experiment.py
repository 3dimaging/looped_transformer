"""
Looped transformer vs. ordinary transformers on Sudoku: build data, train, evaluate.

THE TASK
  Fill in a 9x9 Sudoku. Difficulty is measured in ROUNDS of deduction (see data.py): each round
  fills every cell that is forced right now (naked or hidden single), and those cells unlock the
  next round. Easy puzzles need 2-4 rounds; the hardest singles puzzles here need 12-16, because
  the answer has to travel along a long chain of deductions.

WHY A LOOPED MODEL SHOULD WIN
  One pass of a block can do (part of) one round. A model with a fixed stack of layers can only
  do so many rounds; a looped model reuses one block as many times as the puzzle needs.

TRAINING
  All models see exactly the same puzzles: only EASY-to-MEDIUM ones (at most 7 rounds).
  Testing goes up to 16 rounds (never seen in training), plus a "beyond singles" set that needs
  techniques stronger than the ones in the training puzzles.

Run from the repository root:
  python -m looped_transformer.sudoku.experiment --eval-only  re-run the tests on the saved models (~5 min)
  python -m looped_transformer.sudoku.experiment              retrain everything (~50 min on 2 CPU cores)
  python -m looped_transformer.sudoku.experiment --quick      a few minutes, rough numbers

Outputs: <checkpoint-dir>/{dense8,dense16,looped}.pt, <data-dir>/testsets.npz,
<results-dir>/results.json. With --quick or --smoke, outputs default to runs/sudoku-<mode>/ so the
published checkpoints and results are not overwritten.
"""
import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch

from .evaluate import evaluate
from .model import VARIANTS, SudokuTransformer, checkpoint_name, n_params
from .train import TRAIN_MAX_ROUNDS, build_data, load_testsets, save_testsets, train

DEFAULT_DIRS = {"checkpoint_dir": "checkpoints/sudoku", "data_dir": "data/sudoku", "results_dir": "results/sudoku"}

# name -> (loop count per training step, truncated-backprop window)
TRAIN_SCHEDULE = {
    "Dense-8": (lambda: 1, None),
    "Dense-16": (lambda: 1, None),
    "Looped": (lambda: random.randint(14, 28), 6),
}


def seed_everything(seed=0):
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="Train and evaluate the Sudoku looped/dense transformers.")
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--eval-only", action="store_true", help="reuse saved models and test sets")
    mode.add_argument("--quick", action="store_true", help="smaller data, 400 steps: rough numbers in minutes")
    mode.add_argument("--smoke", action="store_true", help="20 training steps on the quick data: pipeline check only")
    ap.add_argument("--steps", type=int, help="training steps per model (default 2000; 400 with --quick)")
    ap.add_argument("--threads", type=int, default=2, help="torch CPU threads (results were produced with 2)")
    ap.add_argument("--seed", type=int, default=0)
    for key, default in DEFAULT_DIRS.items():
        ap.add_argument("--" + key.replace("_", "-"), help=f"default: {default}")
    args = ap.parse_args(argv)
    run_root = Path("runs") / ("sudoku-quick" if args.quick else "sudoku-smoke") if (args.quick or args.smoke) else None
    for key, default in DEFAULT_DIRS.items():
        if getattr(args, key) is None:
            setattr(args, key, run_root / Path(default).name if run_root else default)
        setattr(args, key, Path(getattr(args, key)))
    if args.steps is None:
        args.steps = 20 if args.smoke else (400 if args.quick else 2000)
    return args


def main(argv=None):
    args = parse_args(argv)
    seed_everything(args.seed)
    torch.set_num_threads(args.threads)
    t_start = time.time()
    testsets_path = args.data_dir / "testsets.npz"

    models = {name: SudokuTransformer(n) for name, n in VARIANTS.items()}
    results = {"params": {}, "train_time_s": {}, "train_max_rounds": TRAIN_MAX_ROUNDS}
    if args.eval_only:
        test_set, beyond_set = load_testsets(testsets_path)
        for name, m in models.items():
            m.load_state_dict(torch.load(args.checkpoint_dir / checkpoint_name(name), map_location="cpu"))
            m.eval()
            results["params"][name] = n_params(m)
    else:
        train_set, test_set, beyond_set = build_data(quick=args.quick or args.smoke)
        args.data_dir.mkdir(parents=True, exist_ok=True)
        save_testsets(testsets_path, test_set, beyond_set)
        args.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        for name, m in models.items():
            loops_fn, bptt = TRAIN_SCHEDULE[name]
            torch.manual_seed(1)
            results["train_time_s"][name] = train(m, train_set, args.steps, loops_fn, name, bptt_last=bptt)
            m.eval()
            results["params"][name] = n_params(m)
            torch.save(m.state_dict(), args.checkpoint_dir / checkpoint_name(name))
    print("Core parameters:", results["params"])

    results.update(evaluate(models, test_set, beyond_set))

    args.results_dir.mkdir(parents=True, exist_ok=True)
    out = args.results_dir / "results.json"
    with open(out, "w") as f:
        json.dump(results, f, indent=1)
    print(f"\nTotal time {time.time() - t_start:.0f}s. Saved {out}")


if __name__ == "__main__":
    main()
