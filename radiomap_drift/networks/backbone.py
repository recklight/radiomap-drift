"""A small MLP that tells the points of a map apart, and how it is trained.

Its position estimate is the mean of the five most probable points, weighted by probability.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from ..alignment.per_scan import LEAST_SD
from ..matching.nearest import held_out
from ..radiomap import survey_points

torch.use_deterministic_algorithms(True)

BATCH = 128
WEIGHT_DECAYS = (0.0, 1e-4)
MOST_EPOCHS = 200
PATIENCE = 20
LEARNING_RATE = 1e-3


class PointClassifier(nn.Module):
    def __init__(self, aps: int, points: int):
        super().__init__()
        self.body = nn.Sequential(
            nn.Linear(aps, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
        )
        self.thin_out = nn.Dropout(0.1)
        self.last = nn.Linear(128, points)

    def classify(self, inner: torch.Tensor) -> torch.Tensor:
        return self.last(self.thin_out(inner))

    def forward(self, scans: torch.Tensor) -> torch.Tensor:
        return self.classify(self.body(scans))


@dataclass
class Locator:
    """A trained network with the scale of its map and the positions of its points."""

    net: PointClassifier
    mean: np.ndarray
    sd: np.ndarray
    points: np.ndarray

    def scaled(self, scans: np.ndarray) -> torch.Tensor:
        return torch.tensor((scans - self.mean) / self.sd, dtype=torch.float32)

    def estimate(self, logits: torch.Tensor) -> np.ndarray:
        probability = torch.softmax(logits, dim=1).detach().numpy()
        best = np.argsort(-probability, axis=1, kind="stable")[:, :5]
        weight = np.take_along_axis(probability, best, axis=1)
        weight = weight / weight.sum(axis=1, keepdims=True)
        return np.einsum("ij,ijc->ic", weight, self.points[best])

    def locate(self, scans: np.ndarray) -> np.ndarray:
        self.net.eval()
        with torch.no_grad():
            return self.estimate(self.net(self.scaled(scans)))


def untrained(map_xy: np.ndarray, map_values: np.ndarray, seed: int):
    """The network as `seed` initializes it, its training inputs and their labels."""
    torch.manual_seed(seed)
    points, member = survey_points(map_xy)
    net = PointClassifier(map_values.shape[1], len(points))
    sd = np.maximum(map_values.std(axis=0), LEAST_SD)
    locator = Locator(net, map_values.mean(axis=0), sd, points)
    return locator, locator.scaled(map_values), torch.tensor(member, dtype=torch.long)


def train(map_xy, map_values, *, seed, epochs, weight_decay, watch=None):
    """`watch` is a pair of positions and scans that are not in the map. With it, training stops
    once their error has not fallen for `PATIENCE` epochs, and the best epoch and its error are
    returned as well."""
    locator, inputs, label = untrained(map_xy, map_values, seed)
    order = np.random.default_rng(seed)
    net, loss = locator.net, nn.CrossEntropyLoss()
    adam = torch.optim.Adam(net.parameters(), lr=LEARNING_RATE, weight_decay=weight_decay)
    best_error, best_epoch = math.inf, 0
    for epoch in range(1, epochs + 1):
        net.train()
        shuffled = order.permutation(len(inputs))
        for start in range(0, len(shuffled), BATCH):
            some = shuffled[start : start + BATCH]
            if len(some) == 1:
                continue  # batch normalization has no variance to work with
            adam.zero_grad()
            loss(net(inputs[some]), label[some]).backward()
            adam.step()
        if watch is not None:
            miss = locator.locate(watch[1]) - watch[0]
            error = float(np.sqrt((miss**2).sum(axis=1)).mean())
            if error < best_error:
                best_error, best_epoch = error, epoch
            elif epoch - best_epoch >= PATIENCE:
                break
    return locator if watch is None else (best_epoch, best_error)


def choose_training(map_xy: np.ndarray, map_values: np.ndarray) -> dict:
    """Weight decay and number of epochs, from the points held out of the map: the decay with the
    lowest mean error, and the median of its best epochs."""
    tried = {}
    for decay in WEIGHT_DECAYS:
        runs = [
            train(
                map_xy[~out],
                map_values[~out],
                seed=0,
                epochs=MOST_EPOCHS,
                weight_decay=decay,
                watch=(map_xy[out], map_values[out]),
            )
            for out in held_out(map_xy)
        ]
        epoch, error = zip(*runs)
        tried[decay] = float(np.mean(error)), int(np.median(epoch))
    decay = min(WEIGHT_DECAYS, key=lambda d: (tried[d][0], d))
    return {"weight_decay": decay, "epochs": tried[decay][1]}
