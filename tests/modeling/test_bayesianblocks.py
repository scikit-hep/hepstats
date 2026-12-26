# Licensed under a 3-clause BSD style license, see LICENSES folder.

from pathlib import Path

import numpy as np

from hepstats.modeling import bayesian_blocks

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


def test_bayesian_blocks_single_value():
    # N == 1 needs N + 1 cell edges; otherwise the peeling loop writes at
    # index -1 and returns only edges[0].
    be = bayesian_blocks(np.array([1.0]))
    assert len(be) == 2
    assert be[0] <= 1.0 <= be[1]


def test_bayesian_blocks_every_cell():
    # Two well-separated values form two blocks, which needs all N + 1 cell
    # edges; otherwise the peeling loop writes at index -1 and drops them.
    be = bayesian_blocks(np.array([0.0, 100.0]), p0=0.9)
    np.testing.assert_allclose(be, [0.0, 50.0, 100.0])
