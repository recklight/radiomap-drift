"""DANN (Ganin et al. 2016): train on the map while a second network tries to tell the map scans
from the pool, and push the features towards making it fail."""

from __future__ import annotations

import math

import numpy as np
import torch
from torch import nn

from .backbone import BATCH, LEARNING_RATE, Locator, untrained


class _TurnGradient(torch.autograd.Function):
    @staticmethod
    def forward(ctx, features, strength):
        ctx.strength = strength
        return features.view_as(features)

    @staticmethod
    def backward(ctx, gradient):
        return -ctx.strength * gradient, None


def train_against_domain(
    map_xy: np.ndarray,
    map_values: np.ndarray,
    pool: np.ndarray,
    *,
    seed: int,
    epochs: int,
    weight_decay: float,
    reversal: float = 1.0,
    domain_weight: float = 1.0,
) -> Locator:
    """`epochs` and `weight_decay` are those chosen for the plain MLP. The reversed gradient grows
    from 0 to `reversal` on the schedule of the paper."""
    locator, inputs, label = untrained(map_xy, map_values, seed)
    net, loss = locator.net, nn.CrossEntropyLoss()
    judge = nn.Sequential(nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, 2))
    both = [*net.parameters(), *judge.parameters()]
    adam = torch.optim.Adam(both, lr=LEARNING_RATE, weight_decay=weight_decay)
    others = locator.scaled(pool)
    order = np.random.default_rng(seed)
    per_epoch = math.ceil(max(len(inputs), len(others)) / BATCH)
    origin = torch.repeat_interleave(torch.tensor([0, 1]), BATCH)
    net.train()
    for step in range(per_epoch * epochs):
        batch = step % per_epoch
        if batch == 0:
            from_map, from_pool = order.permutation(len(inputs)), order.permutation(len(others))
        # the smaller of the two starts again from its beginning
        turn = np.arange(batch * BATCH, (batch + 1) * BATCH)
        here, there = from_map[turn % len(inputs)], from_pool[turn % len(others)]
        strength = reversal * (2 / (1 + math.exp(-10 * step / (per_epoch * epochs))) - 1)
        inner, inner_pool = net.body(inputs[here]), net.body(others[there])
        points = loss(net.classify(inner), label[here])
        verdict = judge(_TurnGradient.apply(torch.cat([inner, inner_pool]), strength))
        total = points + domain_weight * loss(verdict, origin)
        if not torch.isfinite(total):
            raise FloatingPointError(f"the loss of DANN is not finite at step {step}")
        adam.zero_grad()
        total.backward()
        adam.step()
    return locator
