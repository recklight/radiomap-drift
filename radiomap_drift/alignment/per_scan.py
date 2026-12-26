"""Scalings of one scan at a time. They need no pool: the map and the scans are treated alike."""

import numpy as np
from scipy.stats import norm, rankdata

LEAST_SD = 1.0  # dB; a scan or an AP that hardly varies is not blown up


def equalize(scans: np.ndarray) -> np.ndarray:
    """Histogram equalization (HEQ, Fang et al. 2015): the levels of a scan are replaced by the
    normal quantiles of their ranks. Equal levels, the unheard APs above all, share a rank."""
    rank = rankdata(scans, axis=1, method="average")
    return norm.ppf((rank - 0.5) / scans.shape[1])


def zscore_scans(scans: np.ndarray) -> np.ndarray:
    centred = scans - scans.mean(axis=1, keepdims=True)
    return centred / np.maximum(scans.std(axis=1, keepdims=True), LEAST_SD)


SCALINGS = {"raw": lambda scans: scans, "heq": equalize, "zscore": zscore_scans}
