"""Sudoku experiment: looped vs. dense transformers with rule-shaped attention masks."""
from .model import SudokuBlock, SudokuTransformer, load_model, n_params

__all__ = ["SudokuBlock", "SudokuTransformer", "load_model", "n_params"]
