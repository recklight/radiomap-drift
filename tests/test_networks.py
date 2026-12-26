import numpy as np
import pytest

torch = pytest.importorskip("torch")

from radiomap_drift.networks import adversarial, backbone, batchnorm

SHORT = {"seed": 1, "epochs": 4, "weight_decay": 1e-4}


@pytest.fixture
def trained(one_floor, scans_of):
    own, pool, scans = scans_of
    return backbone.train(one_floor["map_xy"], own, **SHORT), pool, scans


def test_training_repeats_bit_for_bit(one_floor, scans_of, trained):
    again = backbone.train(one_floor["map_xy"], scans_of[0], **SHORT)
    np.testing.assert_array_equal(again.locate(trained[2]), trained[0].locate(trained[2]))


def test_estimates_lie_inside_the_map(one_floor, trained):
    locator, pool, scans = trained
    for found in (
        locator.locate(scans),
        batchnorm.adabn(locator, pool, scans),
        batchnorm.sharpen(locator, scans)[0],
    ):
        assert (found >= one_floor["map_xy"].min(axis=0) - 1e-5).all()
        assert (found <= one_floor["map_xy"].max(axis=0) + 1e-5).all()


def test_adaptation_leaves_the_trained_network_alone(trained):
    locator, pool, scans = trained
    before = locator.locate(scans)
    adapted = batchnorm.adabn(locator, pool, scans)
    after_a_step = batchnorm.sharpen(locator, np.vstack([scans, scans]))[0]
    np.testing.assert_array_equal(locator.locate(scans), before)
    assert np.abs(adapted - before).max() > 0 and np.isfinite(after_a_step).all()


def test_adabn_takes_the_statistics_of_the_pool(trained):
    locator, pool, _ = trained
    own, layers = batchnorm._copy_with_layers(locator)
    for layer in layers:
        layer.reset_running_stats()
        layer.momentum = None
        layer.train()
    first = own.net.body[0](own.scaled(pool)).detach()
    own.net(own.scaled(pool))
    np.testing.assert_allclose(layers[0].running_mean, first.mean(dim=0), atol=1e-4)


def test_tent_joins_a_single_scan_to_the_batch_before(trained):
    locator, _, scans = trained
    many = np.vstack([scans] * 2)
    assert batchnorm.sharpen(locator, many[:129])[1]
    assert not batchnorm.sharpen(locator, many[:130])[1]
    assert not batchnorm.sharpen(locator, many[:128])[1]


def test_tent_with_no_learning_rate_only_uses_the_batch(trained):
    locator, _, scans = trained
    still, _ = batchnorm.sharpen(locator, scans[:100], learning_rate=0.0)
    moved, _ = batchnorm.sharpen(locator, scans[:100])
    np.testing.assert_array_equal(still, moved)  # a batch is located before its own step


def test_dann_without_reversal_or_without_its_loss_is_the_same(one_floor, scans_of):
    own, pool, scans = scans_of
    runs = [
        adversarial.train_against_domain(one_floor["map_xy"], own, pool, **SHORT, **off).locate(
            scans
        )
        for off in ({"reversal": 0.0}, {"domain_weight": 0.0}, {})
    ]
    np.testing.assert_array_equal(runs[0], runs[1])
    assert np.abs(runs[2] - runs[0]).max() > 1e-6


def test_dann_stops_when_the_loss_is_not_finite(one_floor, scans_of):
    own, pool, _ = scans_of
    broken = np.where(np.arange(pool.shape[1]) == 0, np.inf, pool)
    with pytest.raises(FloatingPointError, match="DANN"):
        adversarial.train_against_domain(one_floor["map_xy"], own, broken, **SHORT)


def test_the_training_is_chosen_on_points_held_out(one_floor, scans_of, monkeypatch):
    seen = []
    errors = {0.0: [3, 3, 3, 3, 3], 1e-4: [2, 2, 2, 2, 7]}
    epochs = {0.0: [5, 5, 5, 5, 5], 1e-4: [10, 30, 20, 50, 40]}

    def pretend(map_xy, map_values, *, seed, epochs: int, weight_decay, watch):
        held = {tuple(p) for p in watch[0]}
        assert not held & {tuple(p) for p in map_xy}
        seen.append(weight_decay)
        turn = seen.count(weight_decay) - 1
        return table_epochs[weight_decay][turn], errors[weight_decay][turn]

    table_epochs = epochs
    monkeypatch.setattr(backbone, "train", pretend)
    chosen = backbone.choose_training(one_floor["map_xy"], scans_of[0])
    assert chosen == {"weight_decay": 0.0, "epochs": 5}  # a tie at 3 goes to the smaller decay


def test_early_stopping_returns_the_best_epoch(one_floor, scans_of):
    own, _, scans = scans_of
    watch = one_floor["test_xy"], scans
    epoch, error = backbone.train(
        one_floor["map_xy"], own, seed=0, epochs=6, weight_decay=0.0, watch=watch
    )
    full = backbone.train(one_floor["map_xy"], own, seed=0, epochs=epoch, weight_decay=0.0)
    miss = np.linalg.norm(full.locate(scans) - one_floor["test_xy"], axis=1).mean()
    assert 1 <= epoch <= 6 and miss == pytest.approx(error, abs=1e-9)
