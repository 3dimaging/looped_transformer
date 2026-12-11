"""
Sudoku transformers: one block design, used either as a dense stack or as a single looped block.

Attention is restricted to Sudoku's rules: each head looks only along the cell's row, its column,
its box, or all 20 peers. There are no position embeddings.

    SudokuTransformer(8)   Dense-8:  8 different blocks, run once  (8 passes)
    SudokuTransformer(16)  Dense-16: 16 different blocks, run once (16 passes)
    SudokuTransformer(1)   Looped:   1 block, applied n_loops times inside one forward pass

Each loop computes  h = blocks(LayerNorm(h) + puzzle_embedding): the puzzle is re-injected every
loop and nothing is decoded or fed back between loops.
"""
import contextlib

import torch
import torch.nn as nn

from . import data as S

# Model variants used in the experiments: name -> number of unique blocks.
VARIANTS = {"Dense-8": 8, "Dense-16": 16, "Looped": 1}


# ---------------------------------------------------------------------------
# Attention masks that encode the rules: row, column, box, all peers
# ---------------------------------------------------------------------------
def unit_mask(units):
    m = torch.zeros(81, 81, dtype=torch.bool)
    for u in units:
        for i in u:
            for j in u:
                m[i, j] = True
    return m


ROW_M, COL_M, BOX_M = unit_mask(S.ROW), unit_mask(S.COL), unit_mask(S.BOX)
PEER_M = ROW_M | COL_M | BOX_M
HEAD_MASKS = torch.stack([ROW_M, ROW_M, COL_M, COL_M, BOX_M, BOX_M, PEER_M, PEER_M])  # 8 heads
NEG = torch.where(HEAD_MASKS, 0.0, float("-inf"))


class SudokuBlock(nn.Module):
    def __init__(self, d=64, heads=8):
        super().__init__()
        self.h, self.dk = heads, d // heads
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.proj = nn.Linear(d, d)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))

    def forward(self, x):
        B, N, D = x.shape
        q, k, v = self.qkv(self.ln1(x)).view(B, N, 3, self.h, self.dk).permute(2, 0, 3, 1, 4)
        att = (q @ k.transpose(-1, -2)) / self.dk ** 0.5 + NEG
        y = (att.softmax(-1) @ v).transpose(1, 2).reshape(B, N, D)
        x = x + self.proj(y)
        return x + self.mlp(self.ln2(x))


class SudokuTransformer(nn.Module):
    def __init__(self, n_unique=1, d=64):
        super().__init__()
        self.embed = nn.Embedding(10, d)              # 0 = empty, 1..9 = given digit
        self.blocks = nn.ModuleList([SudokuBlock(d) for _ in range(n_unique)])
        self.ln_in, self.ln_f = nn.LayerNorm(d), nn.LayerNorm(d)
        self.head = nn.Linear(d, 9)

    def step(self, h, e):
        h = self.ln_in(h) + e                          # normalise state, re-inject the puzzle
        for blk in self.blocks:
            h = blk(h)
        return h

    def forward(self, x, n_loops=1, bptt_last=None, return_all=False):
        """x: (B, 81) ints, 0 = empty. Returns logits (B, 81, 9) for digits 1..9, or a list of
        them (one per loop) with return_all. bptt_last=k backpropagates through the last k loops only."""
        e = self.embed(x)
        h = torch.zeros_like(e)
        outs = []
        for t in range(n_loops):
            if bptt_last is not None and t == n_loops - bptt_last:
                h = h.detach()
            no_grad = bptt_last is not None and t < n_loops - bptt_last
            with torch.no_grad() if no_grad else contextlib.nullcontext():
                h = self.step(h, e)
            if return_all:
                outs.append(self.head(self.ln_f(h)))
        return outs if return_all else self.head(self.ln_f(h))

    @torch.no_grad()
    def solve(self, x, max_loops=200, patience=3):
        """Adaptive compute: loop until the whole board's prediction stops changing for `patience`
        loops (up to `max_loops`). Each puzzle in the batch stops on its own.
        Returns (boards (B, 81) with givens kept, loops used (B,))."""
        e = self.embed(x)
        h = torch.zeros_like(e)
        B = x.shape[0]
        prev = None
        stable = torch.zeros(B, dtype=torch.long)
        used = torch.full((B,), max_loops)
        final = torch.zeros(B, 81, dtype=torch.long)
        done = torch.zeros(B, dtype=torch.bool)
        for t in range(1, max_loops + 1):
            h = self.step(h, e)
            pred = torch.where(x > 0, x, self.head(self.ln_f(h)).argmax(-1) + 1)   # givens are known
            if prev is not None:
                same = (pred == prev).all(-1)
                stable = torch.where(same, stable + 1, torch.zeros_like(stable))
                newly = (stable >= patience) & ~done
                final[newly] = pred[newly]
                used[newly] = t
                done |= newly
                if done.all():
                    break
            prev = pred
        final[~done] = pred[~done]
        return final, used


def n_params(m):
    """Core (block) parameters, excluding embedding and output head."""
    return sum(p.numel() for p in m.blocks.parameters())


def checkpoint_name(name):
    """'Dense-8' -> 'dense8.pt', 'Looped' -> 'looped.pt'."""
    return f"{name.lower().replace('-', '')}.pt"


def load_model(path, n_unique=1):
    """Load a saved SudokuTransformer in eval mode. n_unique = 1 for the looped model, 8 or 16 for dense."""
    model = SudokuTransformer(n_unique)
    model.load_state_dict(torch.load(path, map_location="cpu"))
    model.eval()
    return model
