# Licensed under a 3-clause BSD style license, see LICENSES folder.

from __future__ import annotations

from math import erfc, sqrt
from types import SimpleNamespace

import numpy as np
import pytest

from hepstats.hypotests import Discovery
from hepstats.hypotests.calculators import AsymptoticCalculator
from hepstats.hypotests.parameters import POI


@pytest.mark.parametrize("z", [0.0, 3.0, 10.0])
def test_discovery_gaussian_tail(monkeypatch, z):
    calculator = AsymptoticCalculator.__new__(AsymptoticCalculator)
    monkeypatch.setattr(calculator, "qobs", lambda *_args, **_kwargs: np.array([z**2]))
    parameter = SimpleNamespace(name="signal", value=0.0, set_value=lambda _value: None, floating=True)

    pvalue, significance = Discovery(calculator, POI(parameter, 0.0)).result(printlevel=0)

    assert pvalue == pytest.approx(erfc(z / sqrt(2)) / 2, rel=1e-12, abs=0)
    assert significance == pytest.approx(z)


@pytest.mark.parametrize(
    ("onesided", "qtilde", "null_zscores", "alt_zscores"),
    [
        (True, False, (12,), (10,)),
        (False, False, (12, 12), (10, 14)),
        (True, True, (37,), (35,)),
        (False, True, (37, 12), (35, 14)),
    ],
)
def test_asymptotic_gaussian_tails(onesided, qtilde, null_zscores, alt_zscores):
    calculator = AsymptoticCalculator.__new__(AsymptoticCalculator)
    qobs = np.array([144.0])
    qalt = np.array([4.0])

    pnull = calculator.pnull(qobs, qalt, onesided=onesided, qtilde=qtilde)
    palt = calculator.palt(qobs, qalt, onesided=onesided, qtilde=qtilde)

    expected_null = sum(erfc(z / sqrt(2)) / 2 for z in null_zscores)
    expected_alt = sum(erfc(z / sqrt(2)) / 2 for z in alt_zscores)
    assert pnull[0] == pytest.approx(expected_null, rel=1e-12, abs=0)
    assert palt[0] == pytest.approx(expected_alt, rel=1e-12, abs=0)
