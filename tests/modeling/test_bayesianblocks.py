# Licensed under a 3-clause BSD style license, see LICENSES folder.

import itertools
from pathlib import Path

import numpy as np
import pytest

from hepstats.modeling import bayesian_blocks
from hepstats.modeling.bayesian_blocks import Prior

answer_dir = Path(__file__).parent / "data"


def test_bayesian_blocks(cmdopt, data_gen):
    be1 = bayesian_blocks(data_gen[0], p0=0.05)
    be2 = bayesian_blocks(data_gen[0], gamma=0.1)
    be3 = bayesian_blocks(data_gen[0], weights=data_gen[2])

    if cmdopt == "generate":
        with open(answer_dir / "answers_bayesian_blocks.npz", "wb") as f:
            np.savez(f, be1=be1, be2=be2, be3=be3)
    elif cmdopt == "test":
        answers = np.load(answer_dir / "answers_bayesian_blocks.npz")
        np.testing.assert_allclose(be1, answers["be1"])
        np.testing.assert_allclose(be2, answers["be2"])
        np.testing.assert_allclose(be3, answers["be3"])
        # assert(np.all(output[1] == answers['be']))


def _best_partition_by_brute_force(data, p0):
    """Edges of the partition with the highest total fitness, found by trying every partition."""
    data = np.sort(data)
    n = data.size
    edges = np.concatenate([data[:1], 0.5 * (data[1:] + data[:-1]), data[-1:]])
    ncp_prior = Prior(p0).calc(n)
    best_fitness, best_edges = -np.inf, None
    for cuts in itertools.product([False, True], repeat=n - 1):
        idx = [0] + [i + 1 for i, cut in enumerate(cuts) if cut] + [n]
        fitness = sum(
            (stop - start) * np.log((stop - start) / (edges[stop] - edges[start]))
            for start, stop in itertools.pairwise(idx)
        )
        fitness -= ncp_prior * (len(idx) - 1)
        if fitness > best_fitness:
            best_fitness, best_edges = fitness, edges[idx]
    return best_edges


@pytest.mark.parametrize("seed", range(30))
def test_bayesian_blocks_finds_optimal_partition(seed):
    # every block must get the same p0 prior penalty, so the result has to be
    # the partition with the highest total fitness
    rng = np.random.default_rng(seed)
    data = np.concatenate([rng.normal(size=6), rng.normal(3, 0.2, size=5)])

    expected = _best_partition_by_brute_force(data, p0=0.05)
    result = bayesian_blocks(data, p0=0.05)

    assert len(result) == len(expected)
    np.testing.assert_allclose(result, expected)
