"""CORAL (Sun et al. 2016): give the map the covariance of the scans taken after the shift."""

import numpy as np
from scipy.linalg import sqrtm

from .per_scan import LEAST_SD


def _scale_like(values: np.ndarray, reference: np.ndarray) -> np.ndarray:
    return (values - reference.mean(axis=0)) / np.maximum(reference.std(axis=0), LEAST_SD)


def _covariance(values: np.ndarray) -> np.ndarray:
    """With the identity added, as in the paper, so that it can be inverted."""
    return np.cov(values, rowvar=False) + np.eye(values.shape[1])


def recolour(map_values, pool, scans) -> tuple[np.ndarray, np.ndarray]:
    """The map with its own covariance taken out and that of the pool put in, and the scans on the
    scale of the pool."""
    own, theirs = _scale_like(map_values, map_values), _scale_like(pool, pool)
    whiten = np.real(np.linalg.inv(sqrtm(_covariance(own))))
    colour = np.real(sqrtm(_covariance(theirs)))
    return own @ whiten @ colour, _scale_like(scans, pool)
