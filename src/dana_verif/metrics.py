"""Verification scores used in the thesis, extracted from the scripts and tested."""

from __future__ import annotations

import numpy as np
from scipy import stats
from scipy.ndimage import center_of_mass, label


def _pairs(fcst, obs):
    f, o = np.asarray(fcst, float).ravel(), np.asarray(obs, float).ravel()
    keep = np.isfinite(f) & np.isfinite(o)
    return f[keep], o[keep]


def continuous(fcst, obs) -> dict[str, float]:
    """Bias, MAE, RMSE and Pearson r over valid pairs (sea points as NaN are skipped)."""
    f, o = _pairs(fcst, obs)
    err = f - o
    r = float(np.corrcoef(f, o)[0, 1]) if f.std() and o.std() else float("nan")
    return {
        "BIAS": float(err.mean()),
        "MAE": float(np.abs(err).mean()),
        "RMSE": float(np.sqrt((err**2).mean())),
        "r": r,
    }


def contingency(fcst, obs, threshold: float) -> tuple[int, int, int, int]:
    """Hits, false alarms, misses and correct negatives for precipitation >= threshold."""
    f, o = _pairs(fcst, obs)
    fy, oy = f >= threshold, o >= threshold
    return (
        int((fy & oy).sum()),
        int((fy & ~oy).sum()),
        int((~fy & oy).sum()),
        int((~fy & ~oy).sum()),
    )


def categorical_indices(a: int, b: int, c: int, d: int) -> dict[str, float]:
    """POD, FAR (ratio), FPR (rate), CSI, PC, FBI and TSS from a contingency table."""

    def ratio(x, y):
        return x / y if y else float("nan")

    pod, fpr = ratio(a, a + c), ratio(b, b + d)
    return {
        "POD": pod,
        "FAR": ratio(b, a + b),
        "FPR": fpr,
        "CSI": ratio(a, a + b + c),
        "PC": ratio(a + d, a + b + c + d),
        "FBI": ratio(a + b, a + c),
        "TSS": pod - fpr,
    }


def sal_simplified(obs, mod, lon_grid, lat_grid, threshold: float, d_max: float):
    """Simplified SAL (Wernli et al., 2008) as used in the thesis.

    * A (amplitude): normalised difference of domain-mean precipitation, in [-2, 2].
    * L (location): distance between the precipitation centres of mass over the largest
      distance in the domain ``d_max``, scaled to [0, 2]. The second term of L (spread of
      the objects around the centre of mass) is not computed.
    * S (structure): normalised difference of the scaled object volumes (total over maximum),
      in [-2, 2], with all objects merged.

    Returns (S, A, L); L and S are NaN when either field has no object over the threshold.
    """
    obs0, mod0 = np.nan_to_num(obs, nan=0.0), np.nan_to_num(mod, nan=0.0)
    m_obs, m_mod = np.nanmean(obs), np.nanmean(mod)
    if m_obs == 0 and m_mod == 0:
        return 0.0, 0.0, 0.0
    amplitude = (m_mod - m_obs) / (0.5 * (m_mod + m_obs))
    mask_obs, mask_mod = obs0 >= threshold, mod0 >= threshold
    if label(mask_obs)[1] == 0 or label(mask_mod)[1] == 0:
        return float("nan"), float(amplitude), float("nan")
    w_obs, w_mod = obs0 * mask_obs, mod0 * mask_mod
    (yo, xo), (ym, xm) = center_of_mass(w_obs), center_of_mass(w_mod)
    p_obs = lon_grid[int(yo), int(xo)], lat_grid[int(yo), int(xo)]
    p_mod = lon_grid[int(ym), int(xm)], lat_grid[int(ym), int(xm)]
    location = min(2.0, 2 * np.hypot(p_obs[0] - p_mod[0], p_obs[1] - p_mod[1]) / d_max)
    v_obs, v_mod = w_obs.sum() / w_obs.max(), w_mod.sum() / w_mod.max()
    structure = (v_mod - v_obs) / (0.5 * (v_mod + v_obs))
    return float(structure), float(amplitude), float(location)


def paired_ttest(abs_err_a, abs_err_b) -> tuple[float, float]:
    """Paired t-test on absolute errors of two experiments at the same points."""
    a, b = _pairs(abs_err_a, abs_err_b)
    res = stats.ttest_rel(a, b)
    return float(res.statistic), float(res.pvalue)


def relative_change(new: float, baseline: float) -> float:
    """Percentage change of a score against the baseline (negative = error reduced)."""
    return 100.0 * (new - baseline) / baseline
