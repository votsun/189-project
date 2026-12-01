"""Gene-level NormLRT selectivity statistic.

NormLRT is the likelihood-ratio statistic that DepMap uses to flag
"strongly selective" dependencies (McDonald et al. 2017, Cell; used by the
DepMap portal and Dempster et al.). For one gene, take its gene-effect scores
across a cohort of cell lines, fit

* a normal distribution by maximum likelihood, and
* an Azzalini skew-t distribution (location xi, scale omega, slant alpha,
  degrees of freedom nu) by maximum likelihood,

and report ``2 * (logL_skew_t - logL_normal)``. Large values mean the scores
are much better described by a skewed, heavy-tailed distribution, which is
what a subset of strongly dependent lines produces.

The reference implementation is the R code the DepMap portal uses
(https://gist.github.com/pgm/92bf5b9e3c80187da1ed14618abc4dc9), which calls
``sn::selm(family = "ST")`` and ``MASS::fitdistr(, "normal")``. This module
is a Python port; see ``docs/normlrt.md`` for where it deviates and how it
was checked against the R code.

NormLRT is a property of a gene **in a cohort**. It is not a label for an
individual cell line, and it must be computed on training cell lines only.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
from scipy import optimize, special

# Settings taken from the DepMap portal code.
MIN_OBSERVATIONS = 10
FALLBACK_NU = (2.0, 5.0, 10.0, 25.0, 50.0, 100.0, 250.0, 500.0, 1000.0)
# DepMap portal definition of "strongly selective".
STRONGLY_SELECTIVE_THRESHOLD = 100.0

# sn::st.mple lower bound for omega and nu.
_TINY = np.finfo(float).eps ** 0.25
_LOG_TINY = np.log(_TINY)
# Upper bound on log(nu); nu = 1e6 is numerically indistinguishable from the
# skew-normal limit and keeps the optimiser away from overflow.
_LOG_NU_MAX = np.log(1e6)
_LOG2 = np.log(2.0)


@dataclass(frozen=True)
class NormLRTResult:
    n_obs: int
    normlrt: float
    loglik_skew_t: float
    loglik_normal: float
    xi: float
    omega: float
    alpha: float
    nu: float
    status: str


def normal_loglik(x: np.ndarray) -> float:
    """Normal log-likelihood at the MLE (variance with denominator n).

    Matches ``MASS::fitdistr(x, "normal")$loglik``.
    """
    x = np.asarray(x, dtype=float)
    n = x.size
    var = np.mean((x - x.mean()) ** 2)
    return float(-0.5 * n * (np.log(2.0 * np.pi * var) + 1.0))


def skew_t_logpdf(x, xi, omega, alpha, nu):
    """Log-density of the Azzalini skew-t (sn ``dst`` with DP parameters)."""
    z = (np.asarray(x, dtype=float) - xi) / omega
    log_t = (
        special.gammaln((nu + 1.0) / 2.0)
        - special.gammaln(nu / 2.0)
        - 0.5 * np.log(nu * np.pi)
        - (nu + 1.0) / 2.0 * np.log1p(z * z / nu)
    )
    w = alpha * z * np.sqrt((nu + 1.0) / (nu + z * z))
    log_T = np.log(special.stdtr(nu + 1.0, w))
    return _LOG2 - np.log(omega) + log_t + log_T


def _negloglik(theta, x, fixed_nu=None):
    xi, log_omega, alpha = theta[:3]
    # Extreme trial parameters can underflow the density (log 0) or overflow
    # exp; those points get the finite penalty below, so silence the warnings.
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        nu = fixed_nu if fixed_nu is not None else np.exp(theta[3])
        ll = np.sum(skew_t_logpdf(x, xi, np.exp(log_omega), alpha, nu))
    # Return a large finite value instead of inf/nan so L-BFGS-B can recover.
    return -ll if np.isfinite(ll) else 1e300


def _bounds(free_nu: bool):
    b = [(None, None), (_LOG_TINY, None), (None, None)]
    if free_nu:
        b.append((_LOG_TINY, _LOG_NU_MAX))
    return b


def _fit(x, start, fixed_nu=None):
    res = optimize.minimize(
        _negloglik,
        np.asarray(start, dtype=float),
        args=(x, fixed_nu),
        method="L-BFGS-B",
        bounds=_bounds(fixed_nu is None),
    )
    return res


def _starting_points(x: np.ndarray) -> list[np.ndarray]:
    """Starts for the free skew-t fit (theta = xi, log omega, alpha, log nu)."""
    mean = x.mean()
    sd = x.std()
    med = np.median(x)
    mad = 1.4826 * np.median(np.abs(x - med))
    scale = mad if mad > _TINY else sd
    skew = np.mean((x - mean) ** 3) / sd**3
    sign = 1.0 if skew >= 0 else -1.0
    return [
        # Near-normal limit: guarantees logL_st >= logL_normal (up to optimiser
        # tolerance), since the skew-t nests the normal as nu -> inf, alpha = 0.
        np.array([mean, np.log(sd), 0.0, _LOG_NU_MAX]),
        # Robust centre, heavy tails, slant in the direction of the skew.
        np.array([med, np.log(scale), sign * 1.0, np.log(5.0)]),
        np.array([med, np.log(scale), 0.0, np.log(10.0)]),
    ]


def skew_t_mle(x) -> tuple[float, np.ndarray, str]:
    """Maximum-likelihood skew-t fit.

    Runs L-BFGS-B from several starting points and keeps the best. Then, as in
    the portal code's fallback, fits with nu fixed at each value of
    ``FALLBACK_NU`` and releases nu from that solution. The portal only uses
    the fallback when the default fit errors; here every candidate is tried and
    the highest likelihood wins, which can only move the fit closer to the
    true maximum.

    Returns ``(loglik, (xi, omega, alpha, nu), status)``.
    """
    x = np.asarray(x, dtype=float)
    best_val, best_theta = np.inf, None

    def consider(res):
        nonlocal best_val, best_theta
        if np.isfinite(res.fun) and res.fun < best_val:
            best_val, best_theta = res.fun, res.x

    for start in _starting_points(x):
        consider(_fit(x, start))

    med = np.median(x)
    sd = x.std()
    for nu in FALLBACK_NU:
        fixed = _fit(x, [med, np.log(sd), 0.0], fixed_nu=nu)
        if np.isfinite(fixed.fun):
            consider(_fit(x, np.append(fixed.x, np.log(nu))))

    if best_theta is None or best_val >= 1e300:
        return np.nan, np.full(4, np.nan), "skew_t_fit_failed"
    xi, log_omega, alpha, log_nu = best_theta
    params = np.array([xi, np.exp(log_omega), alpha, np.exp(log_nu)])
    # sn flags |alpha| > 1000 or nu > 1000 as boundary estimates.
    status = "boundary" if (abs(alpha) > 1000 or params[3] > 1000) else "ok"
    return float(-best_val), params, status


def normlrt(values) -> NormLRTResult:
    """NormLRT for one gene's gene-effect scores across a cohort.

    Missing values are dropped first; fewer than ``MIN_OBSERVATIONS`` remaining
    values gives NaN, as in the portal code.
    """
    x = np.asarray(values, dtype=float)
    x = x[np.isfinite(x)]
    n = int(x.size)
    nan = float("nan")
    if n < MIN_OBSERVATIONS:
        return NormLRTResult(n, nan, nan, nan, nan, nan, nan, nan, "too_few_observations")
    if np.ptp(x) == 0:
        return NormLRTResult(n, nan, nan, nan, nan, nan, nan, nan, "constant")
    ll_norm = normal_loglik(x)
    ll_st, (xi, omega, alpha, nu), status = skew_t_mle(x)
    stat = 2.0 * (ll_st - ll_norm) if np.isfinite(ll_st) else nan
    return NormLRTResult(n, stat, ll_st, ll_norm, xi, omega, alpha, nu, status)


def _normlrt_column(args):
    gene, values = args
    return gene, normlrt(values)


def normlrt_table(
    gene_effect: pd.DataFrame,
    train_ids,
    *,
    n_jobs: int = 1,
    threshold: float = STRONGLY_SELECTIVE_THRESHOLD,
) -> pd.DataFrame:
    """NormLRT for every gene, computed only on the given training cell lines.

    Parameters
    ----------
    gene_effect
        Cell lines (rows, indexed by ModelID) x genes (columns) gene-effect
        scores. NaN entries are treated as missing.
    train_ids
        ModelIDs of the training cell lines. Required, so that selectivity is
        never estimated on validation or test lines by accident.
    n_jobs
        Number of worker processes.
    threshold
        NormLRT cutoff for the ``strongly_selective`` column.

    Returns
    -------
    DataFrame indexed by gene with columns ``n_obs, normlrt, loglik_skew_t,
    loglik_normal, xi, omega, alpha, nu, status, strongly_selective``.
    """
    train_ids = pd.Index(train_ids)
    if not train_ids.is_unique:
        raise ValueError("train_ids contains duplicates")
    missing = train_ids.difference(gene_effect.index)
    if len(missing):
        raise KeyError(f"{len(missing)} train_ids not in gene_effect, e.g. {list(missing[:3])}")
    if not gene_effect.columns.is_unique:
        raise ValueError("gene_effect has duplicate gene columns")

    train = gene_effect.loc[train_ids]
    tasks = [(g, train[g].to_numpy(dtype=float)) for g in train.columns]
    if n_jobs == 1:
        results = map(_normlrt_column, tasks)
        rows = dict(results)
    else:
        with ProcessPoolExecutor(max_workers=n_jobs) as pool:
            rows = dict(pool.map(_normlrt_column, tasks, chunksize=64))

    table = pd.DataFrame.from_dict({g: asdict(r) for g, r in rows.items()}, orient="index")
    table = table.loc[list(train.columns)]
    table.index.name = "gene"
    table["strongly_selective"] = table["normlrt"] > threshold
    return table
