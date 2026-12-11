# Looped Transformer Demos: Sudoku and Maze Reachability

Small, CPU-trainable experiments that show what a **looped transformer** can do that an ordinary
fixed-depth transformer cannot: one shared block, applied repeatedly inside a single forward pass,
can take as many reasoning steps as a problem needs, including more steps than it ever ran in training.

Everything runs on a laptop CPU with PyTorch. All randomness is seeded and nothing is downloaded.

---

## Repository layout

```
looped_transformer/
├── src/looped_transformer/       Python package
│   └── sudoku/
│       ├── data.py               puzzle generator, difficulty rating, backtracking uniqueness check
│       ├── model.py              rule-masked attention block, dense/looped SudokuTransformer
│       ├── train.py              dataset construction, test-set I/O, training loop
│       ├── evaluate.py           solve rates by difficulty, loops curve, beyond-singles set
│       ├── experiment.py         CLI: build data -> train -> evaluate -> results.json
│       └── plots.py              CLI: draws the two figures
├── checkpoints/sudoku/           trained models: looped.pt, dense8.pt, dense16.pt
├── data/sudoku/testsets.npz      test puzzles, solutions, difficulty ratings, "beyond singles" set
├── results/sudoku/               results.json (all numbers behind the figures) and figures/
├── docs/                         slide deck
├── tests/                        pytest suite
└── pyproject.toml
```

## Setup

```bash
pip install -e .            # or: pip install -r requirements.txt
pip install -e ".[dev]"     # adds pytest
pytest                      # a few seconds
```

All commands below are run from the repository root.

---

## 1. Sudoku demo (main demo)

### Files

| Path | What it is |
|---|---|
| `checkpoints/sudoku/looped.pt` | Trained looped model (1 block, about 50K core parameters). |
| `checkpoints/sudoku/dense8.pt` | Trained 8-layer baseline (about 400K core parameters). |
| `checkpoints/sudoku/dense16.pt` | Trained 16-layer baseline (about 800K core parameters). |
| `data/sudoku/testsets.npz` | Test puzzles, their solutions and difficulty ratings, plus the "beyond singles" set. |
| `results/sudoku/results.json` | All numbers behind the figures (written by `experiment`). |
| `results/sudoku/figures/` | `sudoku_results.png` and `sudoku_solving.png`. |

### Quick start

```bash
# Re-run every test on the saved models (about 5 min)
python -m looped_transformer.sudoku.experiment --eval-only
python -m looped_transformer.sudoku.plots

# Or retrain everything from scratch (about 50 min on 2 CPU cores: about 9 min data, about 35 min training)
python -m looped_transformer.sudoku.experiment
python -m looped_transformer.sudoku.plots

# Quicker test of the full pipeline from scratch (rough numbers).
# Writes to runs/sudoku-quick/ so the published checkpoints are not overwritten.
python -m looped_transformer.sudoku.experiment --quick
```

After `pip install -e .` the same commands are also available as `sudoku-experiment` and
`sudoku-plots`. Both take `--checkpoint-dir`, `--data-dir` and `--results-dir` to change where
files are read and written; see `--help`.

### Solve your own puzzle

```python
import torch
from looped_transformer.sudoku import load_model

model = load_model("checkpoints/sudoku/looped.pt", n_unique=1)   # 8 or 16 for the dense baselines

puzzle = [0, 0, 3, 0, 2, 0, 6, 0, 0, ...]   # 81 ints, row by row, 0 = empty
board, loops = model.solve(torch.tensor([puzzle]))
print(board.view(9, 9), "solved in", int(loops), "loops")
```

`solve()` loops until the predicted board stops changing for 3 loops, up to 200 loops.
To run a fixed number of loops instead, use
`model(x, n_loops=64).argmax(-1) + 1` (keep the given digits from the puzzle).
The dense models are run with `n_loops=1`.

### How difficulty is measured

A puzzle's difficulty is the number of **rounds of deduction** it needs. One round fills every cell
that is forced right now, by either of two rules:

- **Naked single:** only one digit fits in the cell.
- **Hidden single:** a digit fits in only one cell of a row, column or box.

The cells filled in one round unlock the next round. Easy puzzles need 1–3 rounds and the hardest
here need 12–22. Puzzles that these two rules cannot finish form the separate
**beyond singles** set. Every puzzle in that set has exactly one solution, checked by backtracking.

### The models

Every model uses the same block. Attention follows the Sudoku rules: two heads each look along the
cell's row, column, box, or all 20 cells that share a unit with it. There are no position embeddings
and the width is d = 64.

| Model | Blocks | How it runs |
|---|---|---|
| Dense-8 | 8 separate blocks | once (8 passes) |
| Dense-16 | 16 separate blocks | once (16 passes) |
| Looped | 1 shared block | looped; trained with 14–28 loops, run with any number at test time |

Each loop of the looped model does the following inside one forward pass:

```
h = block(LayerNorm(h) + puzzle_embedding)
```

The puzzle is re-injected every loop and nothing is decoded or fed back between loops.

**Training:** 2,000 steps, batch 64, AdamW at a learning rate of 2e-3 with a one-cycle schedule.
Training uses **only puzzles needing 1–7 rounds**, with each difficulty sampled equally and the
digits randomly relabelled in every batch. The looped model backpropagates through its last 6 loops
only (truncated backprop, as in Huginn). The loss covers the empty cells only.

### Results (one seeded run)

"Solved" means every empty cell is right.

| Model | Core params | 1–7 rounds (trained) | 8–17 rounds (unseen) | Beyond singles |
|---|---|---|---|---|
| Dense-8 | 400K | 85.4% | 0.0% | 0.0% |
| Dense-16 | 800K | 93.1% | 1.6% | 0.0% |
| Looped, 8 loops | 50K | 78.2% | 0.0% | – |
| Looped, 16 loops | 50K | 97.0% | 10.2% | – |
| **Looped, adaptive** | **50K** | **99.8%** | **78.1%** | **49.7%** |

- **More loops solve more, with the same weights.** On puzzles needing 10 or more rounds:

  | Fixed loops | 16 | 24 | 32 | 48 | 64 |
  |---|---|---|---|---|---|
  | Solved | 6% | 43% | 62% | 74% | 78% |

- **The model thinks longer on harder puzzles.** In adaptive mode it uses about 6 loops on
  1-round puzzles and about 50 on 16-round ones, roughly 2.5 loops per round.
- **It goes far beyond its training loop count.** It never ran more than 28 loops in training, yet
  `results/sudoku/figures/sudoku_solving.png` shows it solving a 22-round puzzle in 93 loops.

### Fairness and caveats

- **Equal compute, equal results.** At equal passes (8 vs 8, 16 vs 16) the looped and dense models
  score about the same. The looped model's advantage is that it can run more passes than any fixed
  stack has, with 8–16× fewer parameters, and choose how many passes each puzzle gets.
- **Deeper dense baselines not tested.** A dense model as deep as the adaptive runs (25–50 layers)
  was not trained.
- **The stopping rule is hand-written.** The adaptive mode's rule ("stop when the answer is stable")
  lives outside the model. A learned exit gate, as in Ouro, would make halting part of the model too.
- **Extra loops are not always smooth.** On one puzzle the number of correct cells dipped between
  loops 16 and 32 before recovering.
- **The task is synthetic, and the attention masks build in the Sudoku rules.** The masks help every
  model equally.

---

## 2. Maze reachability demo

> The maze code (`looped_maze_demo.py`, `maze_plots.py`) and checkpoints are not in this
> repository yet. The results below are from the original run; the slide deck in `docs/` covers both
> experiments. When added, the maze code belongs in `src/looped_transformer/maze/`, alongside `sudoku/`.

### The task

Mark every cell reachable from the start cell in a grid with 35% walls. Each cell attends only to
itself and its 4 neighbours, so one pass spreads the reachable region by one step. Models train on
8×8 mazes only and are tested on 8×8, 16×16 and 24×24 mazes.

### Results

| Model | Core params | 8×8 | 16×16 (unseen) | 24×24 (unseen) |
|---|---|---|---|---|
| Dense-4 | 200K | 28.3% | 1.6% | 0.0% |
| Dense-12 | 600K | 71.9% | 12.4% | 7.8% |
| Looped (adaptive) | 50K | 100% | 100% | 100% |

The same caveats about compute apply. Dense-4 also underfit, even on 8×8.

---

## Why this works

1. **Random loop count during training.** The block cannot rely on one fixed depth, so it learns a
   step that helps every time it is applied.
2. **The input is re-injected every loop.** The puzzle stays in view however many loops run.
3. **LayerNorm before re-injection.** This keeps the hidden state bounded. Without it the state
   grows every loop and never settles; this is how the first maze attempt failed.
4. **Truncated backprop.** Training cost stays low even with many loops.

## Requirements

Python 3.9+ with PyTorch, NumPy and Matplotlib. Tested with PyTorch 2.15, NumPy 2.5 and
Matplotlib 3.11 on CPU. On a different PyTorch version, or on a GPU, results can differ by a few
tenths of a percent because of floating-point differences.
