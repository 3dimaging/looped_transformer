from pathlib import Path

import pytest
import torch

from looped_transformer.sudoku.model import SudokuTransformer, load_model, n_params

ROOT = Path(__file__).resolve().parents[1]


def test_forward_shapes_and_params():
    x = torch.zeros(2, 81, dtype=torch.long)
    looped, dense = SudokuTransformer(1), SudokuTransformer(8)
    assert looped(x, n_loops=3).shape == (2, 81, 9)
    assert len(looped(x, n_loops=3, return_all=True)) == 3
    assert n_params(dense) == 8 * n_params(looped)


def test_truncated_backprop_runs():
    m = SudokuTransformer(1)
    x = torch.randint(0, 10, (2, 81))
    m(x, n_loops=5, bptt_last=2).sum().backward()
    assert m.blocks[0].qkv.weight.grad is not None


def test_solve_keeps_givens():
    m = SudokuTransformer(1).eval()
    x = torch.randint(0, 10, (3, 81))
    board, used = m.solve(x, max_loops=10)
    assert torch.equal(board[x > 0], x[x > 0])
    assert ((used >= 1) & (used <= 10)).all()


@pytest.mark.skipif(not (ROOT / "checkpoints/sudoku/looped.pt").exists(), reason="checkpoint not present")
def test_saved_checkpoints_load():
    for name, n in [("looped", 1), ("dense8", 8), ("dense16", 16)]:
        load_model(ROOT / f"checkpoints/sudoku/{name}.pt", n_unique=n)
