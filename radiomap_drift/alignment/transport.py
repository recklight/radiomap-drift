"""Entropic optimal transport (Courty et al. 2017), with the solver of POT."""

import warnings

import numpy as np


def carry_to_map(map_values, pool, scans, strength: float = 0.1) -> tuple[np.ndarray, bool]:
    """Fit a transport plan from the pool to the map scans and move each test scan with it. Also
    returns whether the solver converged within its 1000 iterations.

    `strength` of the entropy term is my choice; the papers do not give a default for it. A test
    scan is moved by the continuous map of the fitted potentials. That is what POT does from 0.9.4
    on. Older releases move it like its nearest pool scan and give other errors, which is why the
    package asks for 0.9.4.
    """
    import ot

    plan = ot.da.SinkhornTransport(
        reg_e=strength, metric="sqeuclidean", norm="median", max_iter=1000
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        plan.fit(Xs=pool, Xt=map_values)
    converged = not any("did not converge" in str(w.message) for w in caught)
    return plan.transform(Xs=scans), converged
