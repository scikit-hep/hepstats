# Licensed under a 3-clause BSD style license, see LICENSES folder.

from __future__ import annotations

import numpy as np
import pytest

zfit = pytest.importorskip("zfit")

from hepstats.hypotests.calculators.basecalculator import BaseCalculator
from hepstats.hypotests.parameters import POIarray


def test_lossbuilder_applies_explicit_weights():
    obs = zfit.Space("x", limits=(-5.0, 5.0))
    mu = zfit.Parameter("mu", 0.0)
    model = zfit.pdf.Gauss(obs=obs, mu=mu, sigma=1.0)
    data = zfit.Data.from_numpy(obs=obs, array=np.array([-1.0, 1.0]))
    calc = BaseCalculator(zfit.loss.UnbinnedNLL(model=model, data=data), zfit.minimize.Minuit())

    weighted = calc.lossbuilder([model], [data], weights=[np.array([1.0, 3.0])])
    unweighted = calc.lossbuilder([model], [data])

    def difference(loss):
        lo, hi = BaseCalculator(loss, calc.minimizer).obs_nll(POIarray(mu, [-0.5, 0.5]))
        return float(hi - lo)

    assert difference(weighted) == pytest.approx(-2.0)
    assert difference(unweighted) == pytest.approx(0.0)
    np.testing.assert_allclose(zfit.run(weighted.data[0].weights), [1.0, 3.0])
    assert data.weights is None
