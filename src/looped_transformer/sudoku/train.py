"""Dataset construction and the training loop for the Sudoku experiments."""
import random
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import data as S

# All models train only on puzzles needing at most this many rounds of deduction.
TRAIN_MAX_ROUNDS = 7


def build_data(quick=False):
    """Returns (train, test, beyond), each a (puzzles, solutions, rounds) tuple of arrays.
    `beyond` has rounds = -1: singles alone cannot finish those puzzles."""
    t = time.time()
    n_train = 8000 if quick else 30000
    items = S.make_set(int(n_train * 1.6), seed=1, snapshot_every=3)
    items = [it for it in items if 1 <= it[2] <= TRAIN_MAX_ROUNDS][:n_train]
    train = S.to_arrays(items)
    # Test: fresh puzzles (different seeds). Snapshots along each dig give the easy end;
    # fully dug ("minimal") puzzles give the hard end, 8-16 rounds.
    easy = S.make_set(1000 if quick else 3000, seed=2, snapshot_every=6)
    hard = S.make_set(400 if quick else 2500, seed=4)
    test = S.to_arrays(easy + hard)
    # Beyond singles: unique puzzles that singles alone cannot finish.
    rng = random.Random(3)
    beyond = []
    while len(beyond) < (60 if quick else 300):
        sol = S.random_solution(rng)
        p, _ = S.dig_singles(sol, rng)
        p2, extra = S.dig_beyond(p, sol, rng, max_extra=4)
        if extra > 0:
            beyond.append((p2, sol, -1, None))
    beyond = S.to_arrays(beyond)
    print(f"Data: {len(train[0])} training puzzles (1-{TRAIN_MAX_ROUNDS} rounds), "
          f"{len(test[0])} test puzzles, {len(beyond[0])} beyond-singles puzzles  ({time.time() - t:.0f}s)", flush=True)
    return train, test, beyond


def save_testsets(path, test, beyond):
    np.savez(path, test_puz=test[0], test_sol=test[1], test_rounds=test[2],
             beyond_puz=beyond[0], beyond_sol=beyond[1])


def load_testsets(path):
    """Returns (test, beyond) as saved by save_testsets."""
    T = np.load(path)
    return (T["test_puz"], T["test_sol"], T["test_rounds"]), (T["beyond_puz"], T["beyond_sol"], None)


def batch_from(arrays, idx, rng):
    """Random digit relabelling: a free, exact augmentation (any permutation of 1..9 keeps it a valid Sudoku)."""
    puz, sol, _ = arrays
    p, s = puz[idx], sol[idx]
    perm = np.concatenate([[0], rng.permutation(9) + 1])
    return torch.from_numpy(perm[p]), torch.from_numpy(perm[s])


def train(model, arrays, steps, loops_fn, label, batch=64, lr=2e-3, bptt_last=None, seed=0):
    """Each batch samples difficulties evenly (1..TRAIN_MAX_ROUNDS), since easy puzzles dominate the pool.
    loops_fn() gives the loop count for each step. Loss covers empty cells only. Returns seconds taken."""
    rng = np.random.default_rng(seed)
    groups = [np.where(arrays[2] == r)[0] for r in range(1, TRAIN_MAX_ROUNDS + 1)]
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.1)
    t0 = time.time()
    for step in range(steps):
        idx = np.array([rng.choice(groups[g]) for g in rng.integers(0, len(groups), batch)])
        x, y = batch_from(arrays, idx, rng)
        logits = model(x, n_loops=loops_fn(), bptt_last=bptt_last)
        empty = x == 0
        loss = F.cross_entropy(logits[empty], y[empty] - 1)
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if (step + 1) % 250 == 0:
            print(f"  [{label}] step {step + 1:5d}  loss {loss.item():.4f}  ({time.time() - t0:.0f}s)", flush=True)
    return time.time() - t0
