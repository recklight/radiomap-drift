import numpy as np
import pytest

from radiomap_drift.alignment import coral, per_scan, transport


@pytest.mark.parametrize("scale", [per_scan.equalize, per_scan.zscore_scans])
def test_an_offset_of_the_phone_disappears(scale):
    scans = np.random.default_rng(0).integers(-90, -30, (5, 8)).astype(float)
    np.testing.assert_allclose(scale(scans - 7), scale(scans), atol=1e-12)


def test_heq_sees_only_the_order_and_gives_ties_one_value():
    a = per_scan.equalize(np.array([[-40.0, -60, -110, -110]]))
    b = per_scan.equalize(np.array([[-30.0, -99, -110, -110]]))
    np.testing.assert_array_equal(a, b)
    assert a[0, 2] == a[0, 3] and a[0, 0] > a[0, 1] > a[0, 2]


def test_a_flat_scan_is_not_blown_up():
    out = per_scan.zscore_scans(np.array([[-60.0, -60.0, -60.1]]))
    assert np.abs(out).max() < 0.1


def test_coral_gives_the_map_the_covariance_of_the_pool():
    rng = np.random.default_rng(1)
    own = rng.normal(size=(4000, 3)) @ np.array([[9, 2, 0], [0, 7, 1], [0, 0, 8.0]]) - 60
    pool = rng.normal(size=(4000, 3)) @ np.array([[5, 0, 3], [0, 6, 0], [0, 0, 7.0]]) - 70
    moved, scans = coral.recolour(own, pool, pool)
    # both sides get the identity added, so with unit variances the covariances agree only roughly
    np.testing.assert_allclose(np.cov(moved.T), np.cov(scans.T), atol=0.25)
    np.testing.assert_allclose(scans.mean(axis=0), 0, atol=1e-9)


def test_coral_with_an_ap_the_pool_never_hears(scans_of):
    own, pool, scans = scans_of
    pool, scans = pool.copy(), scans.copy()
    pool[:, 0] = scans[:, 0] = -110
    moved, placed = coral.recolour(own, pool, scans)
    assert np.isfinite(moved).all() and np.isfinite(placed).all()
    assert (placed[:, 0] == 0).all()


def test_transport_ends_between_the_scans_of_the_map(scans_of):
    own, pool, scans = scans_of
    moved, converged = transport.carry_to_map(own, pool, scans)
    assert converged
    assert (moved >= own.min(axis=0) - 1e-9).all() and (moved <= own.max(axis=0) + 1e-9).all()


def test_transport_moves_a_new_scan_by_the_continuous_map(scans_of):
    """POT before 0.9.4 moves a scan that is not in the pool like its nearest pool scan."""
    import ot

    own, pool, scans = scans_of
    moved, _ = transport.carry_to_map(own, pool, scans)
    settings = {"reg_e": 0.1, "metric": "sqeuclidean", "norm": "median", "max_iter": 1000}
    plan = ot.da.SinkhornTransport(**settings, out_of_sample_map="continuous")
    np.testing.assert_allclose(moved, plan.fit(Xs=pool, Xt=own).transform(Xs=scans), atol=1e-9)
    near = ((scans[:, None] - pool[None]) ** 2).sum(-1).argmin(axis=1)
    like_nearest = plan.transform(Xs=pool)[near] + scans - pool[near]
    assert np.abs(moved - like_nearest).max() > 1


def test_a_plan_that_does_not_converge_is_reported(scans_of, monkeypatch):
    import ot

    def one_step(self, **settings):
        original(self, **{**settings, "max_iter": 1})

    original = ot.da.SinkhornTransport.__init__
    monkeypatch.setattr(ot.da.SinkhornTransport, "__init__", one_step)
    assert not transport.carry_to_map(*scans_of, strength=0.001)[1]
