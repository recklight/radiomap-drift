"""Two adaptations that touch only the batch normalization of a trained network."""

from __future__ import annotations

import copy

import numpy as np
import torch
from torch import nn

from .backbone import BATCH, LEARNING_RATE, Locator

ORDER_SEED = 20261130


def _copy_with_layers(locator: Locator) -> tuple[Locator, list[nn.BatchNorm1d]]:
    own = copy.copy(locator)
    own.net = copy.deepcopy(locator.net).eval()
    return own, [m for m in own.net.modules() if isinstance(m, nn.BatchNorm1d)]


def adabn(locator: Locator, pool: np.ndarray, scans: np.ndarray) -> np.ndarray:
    """AdaBN (Li et al. 2018): mean and variance of every layer are measured again on the pool."""
    own, layers = _copy_with_layers(locator)
    for layer in layers:
        layer.reset_running_stats()
        layer.momentum = None  # a plain average over the batches
        layer.train()
    inputs = own.scaled(pool)
    with torch.no_grad():
        for start in range(0, len(inputs), 512):
            some = inputs[start : start + 512]
            if start == 0 or len(some) > 1:  # a last batch of one scan has no variance
                own.net(some)
    return own.locate(scans)


def sharpen(
    locator: Locator, scans: np.ndarray, learning_rate: float = LEARNING_RATE
) -> tuple[np.ndarray, bool]:
    """TENT (Wang et al. 2021): on each batch of test scans, one step that makes the answers more
    certain, taken on the scale and shift of the batch normalization alone.

    A batch is located before its own step. A last batch of a single scan is joined to the one
    before; whether that happened is returned too.
    """
    own, layers = _copy_with_layers(locator)
    own.net.requires_grad_(False)
    free = []
    for layer in layers:
        layer.train()  # normalize by the batch at hand
        free += [layer.weight.requires_grad_(True), layer.bias.requires_grad_(True)]
    adam = torch.optim.Adam(free, lr=learning_rate)
    inputs = own.scaled(scans)
    order = np.random.default_rng(ORDER_SEED).permutation(len(inputs))
    cuts = list(range(BATCH, len(order), BATCH))
    joined = bool(cuts) and len(order) - cuts[-1] == 1
    if joined:
        cuts.pop()
    found = np.empty((len(inputs), 2))
    for some in np.split(order, cuts):
        logits = own.net(inputs[some])
        found[some] = own.estimate(logits)
        certainty = torch.softmax(logits, dim=1) * torch.log_softmax(logits, dim=1)
        adam.zero_grad()
        (-certainty.sum(dim=1).mean()).backward()
        adam.step()
    return found, joined
