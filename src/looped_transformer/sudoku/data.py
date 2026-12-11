"""
Sudoku puzzle generator with a difficulty rating.

Difficulty = how many ROUNDS of simple deduction the puzzle needs. One round looks at every
empty cell at once and fills every cell that is forced by
  * a naked single  : the cell has only one digit left that its row, column and box allow, or
  * a hidden single : a digit can go in only one cell of some row, column or box.
Cells filled in one round can unlock more cells in the next, so a hard puzzle is one where the
answer has to be passed along a long chain of rounds.  A puzzle that singles alone can finish
has exactly one solution, so no separate uniqueness check is needed for those.

Puzzles that singles alone cannot finish ("beyond singles") need harder techniques or guessing;
those are generated with a full backtracking uniqueness check.
"""
import random

import numpy as np

ALL = 0x1FF  # bits 0..8 = digits 1..9
ROW = [[r * 9 + c for c in range(9)] for r in range(9)]
COL = [[r * 9 + c for r in range(9)] for c in range(9)]
BOX = [[(br * 3 + i) * 9 + bc * 3 + j for i in range(3) for j in range(3)] for br in range(3) for bc in range(3)]
UNITS = ROW + COL + BOX
PEERS = [sorted({p for u in UNITS if i in u for p in u} - {i}) for i in range(81)]
BIT = {d: 1 << (d - 1) for d in range(1, 10)}
POPCOUNT = [bin(m).count("1") for m in range(512)]
LOWDIGIT = [(m & -m).bit_length() for m in range(512)]  # digit of a single-bit mask


def candidates(g):
    cand = [0] * 81
    for i in range(81):
        if g[i] == 0:
            used = 0
            for p in PEERS[i]:
                if g[p]:
                    used |= BIT[g[p]]
            cand[i] = ALL & ~used
    return cand


def singles_rounds(puzzle):
    """Run synchronous rounds of naked + hidden singles.
    Returns (rounds, solved_grid or None, round_filled) where round_filled[i] is the round in
    which cell i was filled (0 for givens)."""
    g = list(puzzle)
    when = [0 if v else -1 for v in g]
    rounds = 0
    while 0 in g:
        cand = candidates(g)
        found = {}
        for i in range(81):
            if g[i] == 0:
                if cand[i] == 0:
                    return rounds, None, when            # contradiction
                if POPCOUNT[cand[i]] == 1:
                    found[i] = LOWDIGIT[cand[i]]
        for u in UNITS:
            for d in range(1, 10):
                b = BIT[d]
                spots = [i for i in u if g[i] == 0 and cand[i] & b]
                if len(spots) == 1:
                    found[spots[0]] = d
        if not found:
            return rounds, None, when                     # stuck: needs more than singles
        rounds += 1
        for i, d in found.items():
            g[i] = d
            when[i] = rounds
    return rounds, g, when


def count_solutions(puzzle, limit=2):
    """Backtracking (most-constrained cell first). Stops after `limit` solutions."""
    g = list(puzzle)
    count = 0

    def rec():
        nonlocal count
        best, best_c = -1, 10
        cand = candidates(g)
        for i in range(81):
            if g[i] == 0:
                c = POPCOUNT[cand[i]]
                if c == 0:
                    return
                if c < best_c:
                    best, best_c = i, c
        if best == -1:
            count += 1
            return
        m = cand[best]
        while m:
            b = m & -m
            m ^= b
            g[best] = b.bit_length()
            rec()
            if count >= limit:
                return
        g[best] = 0

    rec()
    return count


def random_solution(rng):
    """A random valid full grid: a base pattern shuffled by the symmetries of Sudoku."""
    bands = rng.sample(range(3), 3)
    rows = [b * 3 + r for b in bands for r in rng.sample(range(3), 3)]
    stacks = rng.sample(range(3), 3)
    cols = [s * 3 + c for s in stacks for c in rng.sample(range(3), 3)]
    digits = rng.sample(range(1, 10), 9)
    base = lambda r, c: (3 * (r % 3) + r // 3 + c) % 9
    g = [digits[base(r, c)] for r in rows for c in cols]
    if rng.random() < 0.5:
        g = [g[c * 9 + r] for r in range(9) for c in range(9)]
    return g


def dig_singles(sol, rng, snapshot_every=None):
    """Remove cells in random order, keeping the puzzle solvable by singles.
    Returns the final (minimal) puzzle, plus snapshots along the way if asked."""
    p = list(sol)
    snaps = []
    order = list(range(81))
    rng.shuffle(order)
    removed = 0
    for i in order:
        keep = p[i]
        p[i] = 0
        if singles_rounds(p)[1] is None:
            p[i] = keep
        else:
            removed += 1
            if snapshot_every and removed % snapshot_every == 0:
                snaps.append(list(p))
    return p, snaps


def dig_beyond(puzzle, sol, rng, max_extra=12):
    """Keep removing cells from a singles-minimal puzzle while the solution stays unique.
    The result can no longer be finished by singles alone."""
    p = list(puzzle)
    cells = [i for i in range(81) if p[i]]
    rng.shuffle(cells)
    extra = 0
    for i in cells:
        keep = p[i]
        p[i] = 0
        if count_solutions(p) == 1:
            extra += 1
            if extra >= max_extra:
                break
        else:
            p[i] = keep
    return p, extra


def make_set(count, seed, min_clues=0, snapshot_every=None):
    """Singles-solvable puzzles. With snapshot_every, each dig also contributes intermediate
    (easier) puzzles, which makes a wide spread of difficulties cheaply."""
    rng = random.Random(seed)
    out = []
    while len(out) < count:
        sol = random_solution(rng)
        final, snaps = dig_singles(sol, rng, snapshot_every)
        for p in snaps + [final]:
            if sum(1 for v in p if v) >= min_clues:
                r, _, when = singles_rounds(p)
                out.append((p, sol, r, when))
    return out[:count]


def to_arrays(items):
    puz = np.array([p for p, *_ in items], dtype=np.int64)
    sol = np.array([s for _, s, *_ in items], dtype=np.int64)
    rounds = np.array([r for _, _, r, _ in items], dtype=np.int64)
    return puz, sol, rounds
