# Licensed under a 3-clause BSD style license, see LICENSES folder.
from __future__ import annotations

import warnings
from typing import Any, Final

import numpy as np

from ..utils import eval_pdf
from ..utils.fit.api_check import is_valid_pdf
from .exceptions import ModelNotFittedToData
from .warnings import AboveToleranceWarning

_ATOL_WARNING: Final[float] = 5e-3
_ATOL_EXCEPTIONS: Final[float] = 5e-2


def is_sum_of_extended_pdfs(model) -> bool:
    """Checks if the input model is a sum of extended models.

    Args:
         model: the input model/pdf

    Returns:
         True if the model is a sum of extended models, False if not.
    """
    if not hasattr(model, "get_models"):
        return False

    return all(m.is_extended for m in model.get_models()) and model.is_extended


def compute_sweights(
    model,
    x: np.ndarray,
    *,
    sample_weight: np.ndarray | None = None,
    atol_exceptions: float | None = _ATOL_EXCEPTIONS,
) -> dict[Any, np.ndarray]:
    """Computes sWeights from probability density functions for different components/species in a fit model
    (for instance signal and background) fitted on some data `x`.

    i.e. model = Nsig * pdf_signal + Nbkg * pdf_bkg

    Args:
        model: sum of extended pdfs.
        x: data on which `model` is fitted
        sample_weight: Optional per-event weights used in the evaluation of the
            Maximum Likelihood Sum Rule and inverse covariance matrix. If
            provided, the inverse covariance matrix is computed as

                Vinv = pN.T @ (sample_weight[:, None] * pN)

            where ``pN`` contains the component PDFs divided by the total
            extended PDF. If ``None``, the original unweighted calculation is
            used. This can be useful when the fitted sample represents a
            weighted distribution, for example in efficiency-corrected studies.
        atol_exceptions: absolute tolerance to check if the Maximum Likelihood Sum Rule sanity check,
            described in equation 17 of arXiv:physics/0402083, failed. Sum of yields should be 1 with
            an absolute tolerance of `atol_exceptions` (defaults to ``5e-2``).

    Returns:
        dictionary with yield parameters as keys, and sWeights for correspoind species as values.

    Example with **zfit**:

        Imports:

        >>> import numpy as np
        >>> import zfit
        >>> from zfit.loss import ExtendedUnbinnedNLL
        >>> from zfit.minimize import Minuit

        Definition of the bounds and yield of background and signal species:

        >>> bounds = (0.0, 3.0)
        >>> nbkg = 10000
        >>> nsig = 5000
        >>> obs = zfit.Space('x', limits=bounds)

        Generation of data:

        >>> bkg = np.random.exponential(0.5, nbkg)
        >>> peak = np.random.normal(1.2, 0.1, nsig)
        >>> data = np.concatenate((bkg, peak))
        >>> data = data[(data > bounds[0]) & (data < bounds[1])]
        >>> N = data.size
        >>> data = zfit.data.Data.from_numpy(obs=obs, array=data)

        Model definition:

        >>> mean = zfit.Parameter("mean", 1.2, 0.5, 2.0)
        >>> sigma = zfit.Parameter("sigma", 0.1, 0.02, 0.2)
        >>> lambda_ = zfit.Parameter("lambda", -2.0, -4.0, -1.0)
        >>> Nsig = zfit.Parameter("Nsig", nsig, 0., N)
        >>> Nbkg = zfit.Parameter("Nbkg", nbkg, 0., N)
        >>> signal = zfit.pdf.Gauss(obs=obs, mu=mean, sigma=sigma).create_extended(Nsig)
        >>> background = zfit.pdf.Exponential(obs=obs, lambda_=lambda_).create_extended(Nbkg)
        >>> tot_model = zfit.pdf.SumPDF([signal, background])

        Loss construction and minimization:

        >>> loss = ExtendedUnbinnedNLL(model=signal + background, data=data)
        >>> minimizer = Minuit()
        >>> minimum = minimizer.minimize(loss)

        sWeights computation:

        >>> from hepstats.splot import compute_sweights
        >>> sweights = compute_sweights(tot_model, data)
        >>> print(sweights)
        {<zfit.Parameter 'Nsig' floating=True value=4985>: array([-0.09953299, -0.09953299, -0.09953299, ...,
        0.78689884, 1.08823111,  1.05948873]),
        <zfit.Parameter 'Nbkg' floating=True value=9989>: array([ 1.09953348,  1.09953348,  1.09953348, ...,
        0.21310097, -0.08823153, -0.05948912])}
    """

    if not is_valid_pdf(model):
        msg = f"{model} is not a valid pdf!"
        raise ValueError(msg)
    if not is_sum_of_extended_pdfs(model):
        msg = f"Input model, {model}, should be a sum of extended pdfs!"
        raise ValueError(msg)

    models = model.get_models()
    yields = [m.get_yield() for m in models]

    p = np.vstack([eval_pdf(m, x) for m in models]).T
    Nx = eval_pdf(model, x, allow_extended=True)
    pN = p / Nx[:, None]
    if sample_weight is None:
        MLSR = np.sum(pN, axis=0)
        Vinv = pN.T.dot(pN)
    else:
        sample_weight = np.asarray(sample_weight, dtype=float)

        if sample_weight.ndim != 1:
            msg_0 = "sample_weight must be a 1D array."
            raise ValueError(msg_0)

        if len(sample_weight) != pN.shape[0]:
            msg_0 = "sample_weight must have the same length as x."
            raise ValueError(msg_0)

        MLSR = np.sum(sample_weight[:, None] * pN, axis=0)
        Vinv = pN.T @ (sample_weight[:, None] * pN)
    if atol_exceptions is None:
        atol_exceptions = _ATOL_EXCEPTIONS

    def msg_fn(tolerance):
        msg = (
            "The Maximum Likelihood Sum Rule sanity check, described in equation 17 of"
            + " arXiv:physics/0402083, failed. According to this check the following quantities\n"
        )
        for y, mlsr in zip(yields, MLSR, strict=True):
            msg += f"\t* {y.name}: {mlsr},\n"
        msg += f"should be equal to 1.0 with an absolute tolerance of {tolerance}."
        return msg

    if not np.allclose(MLSR, 1, atol=atol_exceptions):
        msg = msg_fn(atol_exceptions)
        msg += " The numbers suggest that the model is not fitted to the data. Please check your fit."
        raise ModelNotFittedToData(msg)

    if not np.allclose(MLSR, 1, atol=_ATOL_WARNING):
        msg = msg_fn(_ATOL_WARNING)
        msg += " If the fit to the data is good please ignore this warning."
        warnings.warn(msg, AboveToleranceWarning, stacklevel=2)

    V = np.linalg.inv(Vinv)

    sweights = p.dot(V) / Nx[:, None]

    return {y: sweights[:, i] for i, y in enumerate(yields)}
