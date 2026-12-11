import random

from looped_transformer.sudoku import data as S


def is_valid_grid(g):
    return all(sorted(g[i] for i in u) == list(range(1, 10)) for u in S.UNITS)


def test_random_solution_is_valid():
    rng = random.Random(0)
    for _ in range(20):
        assert is_valid_grid(S.random_solution(rng))


def test_dig_singles_keeps_puzzle_solvable_by_singles():
    rng = random.Random(0)
    for _ in range(5):
        sol = S.random_solution(rng)
        p, _ = S.dig_singles(sol, rng)
        rounds, solved, when = S.singles_rounds(p)
        assert solved == sol
        assert rounds >= 1
        assert all((when[i] == 0) == bool(p[i]) for i in range(81))


def test_dig_beyond_keeps_unique_solution():
    rng = random.Random(1)
    sol = S.random_solution(rng)
    p, _ = S.dig_singles(sol, rng)
    p2, extra = S.dig_beyond(p, sol, rng, max_extra=2)
    assert S.count_solutions(p2) == 1
    if extra:
        assert S.singles_rounds(p2)[1] is None
