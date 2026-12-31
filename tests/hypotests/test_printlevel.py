# Licensed under a 3-clause BSD style license, see LICENSES folder.

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from hepstats.hypotests.core.confidence_interval import ConfidenceInterval
from hepstats.hypotests.core.discovery import Discovery
from hepstats.hypotests.core.upperlimit import UpperLimit


def _calculator():
    parameter = object()
    x = np.linspace(0.0, 4.0, 9)
    poi = SimpleNamespace(parameter=parameter, values=x, name="mu")
    calc = SimpleNamespace(
        bestfit=SimpleNamespace(params={parameter: {"value": 2.0}}),
        pvalue=lambda *_args, **_kwargs: (np.array([0.01]), None),
    )
    return calc, poi, x


@pytest.mark.parametrize("printlevel", [0, 1])
@pytest.mark.parametrize("CLs", [False, True])
def test_upperlimit_printlevel(capsys, printlevel, CLs):
    calc, poi, x = _calculator()
    ul = UpperLimit.__new__(UpperLimit)
    ul._calculator = calc
    ul._poinull = poi
    pvalues = dict.fromkeys(
        ["cls", "clsb", "expected", "expected_p1", "expected_m1", "expected_p2", "expected_m2"], 1.0 - 0.2 * x
    )
    ul.pvalues = lambda *_args, **_kwargs: pvalues

    limits = ul.upperlimit(alpha=0.4, CLs=CLs, printlevel=printlevel)
    out = capsys.readouterr().out

    if printlevel:
        assert out.splitlines() == [
            f"Observed upper limit: mu = {limits['observed']}",
            f"Expected upper limit: mu = {limits['expected']}",
            f"Expected upper limit +1 sigma: mu = {limits['expected_p1']}",
            f"Expected upper limit -1 sigma: mu = {limits['expected_m1']}",
            f"Expected upper limit +2 sigma: mu = {limits['expected_p2']}",
            f"Expected upper limit -2 sigma: mu = {limits['expected_m2']}",
        ]
    else:
        assert out == ""
    assert limits["observed"] == pytest.approx(3.0)


@pytest.mark.parametrize("printlevel", [0, 1])
def test_confidence_interval_printlevel(capsys, printlevel):
    calc, poi, x = _calculator()
    ci = ConfidenceInterval.__new__(ConfidenceInterval)
    ci._calculator = calc
    ci._poinull = poi
    ci._qtilde = False
    ci.pvalues = lambda: 1.0 - 0.2 * (x - 2.0) ** 2

    bands = ci.interval(alpha=0.5, printlevel=printlevel)
    out = capsys.readouterr().out

    if printlevel:
        assert "Confidence interval on mu:" in out
        assert f"{bands['lower']} < mu < {bands['upper']} at 50.0% C.L." in out
    else:
        assert out == ""


@pytest.mark.parametrize("printlevel", [0, 1])
def test_discovery_printlevel(capsys, printlevel):
    calc, poi, _ = _calculator()
    discovery = Discovery.__new__(Discovery)
    discovery._calculator = calc
    discovery._poinull = poi

    pvalue, significance = discovery.result(printlevel=printlevel)
    out = capsys.readouterr().out

    if printlevel:
        assert out.splitlines() == [
            f"p_value for the Null hypothesis = {pvalue}",
            f"Significance (in units of sigma) = {significance}",
        ]
    else:
        assert out == ""
