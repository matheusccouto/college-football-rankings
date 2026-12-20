"""Probit bookkeeping shared by research experiments.

A model supplies ordered pairwise win probabilities. This module only turns
them into ratings in points, with one global position bias fitted jointly.
"""

import math
from dataclasses import dataclass

import numpy as np

from college_football_rankings.rankings import SIGMA

PRIOR_SD = 25.0
WEIGHT = 0.5  # every pair is asked in both orders
EPS = 1e-10


@dataclass(frozen=True)
class Observation:
    """One ordered answer: ``first`` beats ``second`` with ``probability``."""

    first: str
    second: str
    probability: float


@dataclass(frozen=True)
class Fit:
    """Fitted ratings plus the diagnostics worth publishing."""

    ratings: dict[str, float]
    gamma: float
    residual_mae: float
    order_inconsistency: float
    n_pairs: int
    n_observations: int


def _phi(z: np.ndarray) -> np.ndarray:
    return np.array([0.5 * (1.0 + math.erf(float(v) / math.sqrt(2.0))) for v in z])


def fit(
    teams: list[str],
    observations: list[Observation],
    *,
    start: np.ndarray | None = None,
) -> Fit:
    """Fit ratings and the position bias to ordered pairwise answers.

    Thurstone-Mosteller: ``q = Phi((r_i - r_j + gamma) / SIGMA)``, ratings
    in points, ``gamma`` the points worth being listed first. The loss is
    convex, so Newton steps with a backtracking line search converge fast.
    """
    if not observations:
        msg = "no observations to fit"
        raise ValueError(msg)
    n = len(teams)
    index = {team: position for position, team in enumerate(teams)}
    columns = np.array(
        [[index[o.first], index[o.second], n] for o in observations], dtype=int
    )
    coefficients = np.tile(np.array([1.0, -1.0, 1.0]) / SIGMA, (len(observations), 1))
    probabilities = np.clip([o.probability for o in observations], 0.0, 1.0)

    def loss(params: np.ndarray) -> float:
        q = np.clip(_phi(np.sum(coefficients * params[columns], axis=1)), EPS, 1 - EPS)
        entropy = -probabilities * np.log(q) - (1 - probabilities) * np.log(1 - q)
        prior = float(np.sum(params[:n] ** 2)) / (2 * PRIOR_SD**2)
        return float(WEIGHT * np.sum(entropy) + prior)

    params = np.zeros(n + 1) if start is None else start.copy()
    current = loss(params)
    for _ in range(100):
        z = np.clip(np.sum(coefficients * params[columns], axis=1), -8.0, 8.0)
        q = np.clip(_phi(z), EPS, 1 - EPS)
        density = np.exp(-0.5 * z**2) / math.sqrt(2 * math.pi)
        ratio = density / (q * (1 - q))
        gradient_z = WEIGHT * ratio * (q - probabilities)
        ratio_prime = ratio * (-z - density * (1 - 2 * q) / (q * (1 - q)))
        hessian_z = np.maximum(
            WEIGHT * (ratio_prime * (q - probabilities) + ratio * density), 0.0
        )
        gradient = np.zeros(n + 1)
        np.add.at(gradient, columns, coefficients * gradient_z[:, None])
        gradient[:n] += params[:n] / PRIOR_SD**2
        hessian = np.zeros((n + 1, n + 1))
        blocks = hessian_z[:, None, None] * (
            coefficients[:, :, None] * coefficients[:, None, :]
        )
        np.add.at(hessian, (columns[:, :, None], columns[:, None, :]), blocks)
        hessian[np.arange(n), np.arange(n)] += 1.0 / PRIOR_SD**2
        hessian[n, n] += 1e-9
        step = np.linalg.solve(hessian, gradient)
        scale, candidate = 1.0, current
        while scale > EPS:
            candidate = loss(params - scale * step)
            if candidate <= current:
                break
            scale /= 2
        params, current = params - scale * step, min(current, candidate)
        if float(np.max(np.abs(scale * step))) < EPS:
            break

    ratings = params[:n] - np.mean(params[:n])
    fitted = _phi(np.sum(coefficients * params[columns], axis=1))
    return Fit(
        ratings={team: float(ratings[i]) for i, team in enumerate(teams)},
        gamma=float(params[n]),
        residual_mae=float(np.mean(np.abs(probabilities - fitted))),
        order_inconsistency=order_inconsistency(observations),
        n_pairs=len({frozenset((o.first, o.second)) for o in observations}),
        n_observations=len(observations),
    )


def order_inconsistency(observations: list[Observation]) -> float:
    """Mean ``|p_AB + p_BA - 1|`` over pairs asked in both orders."""
    by_direction = {(o.first, o.second): o.probability for o in observations}
    gaps = [
        abs(p + by_direction[second, first] - 1.0)
        for (first, second), p in by_direction.items()
        if first < second and (second, first) in by_direction
    ]
    return sum(gaps) / len(gaps) if gaps else 0.0


def pair_bundles(observations: list[Observation]) -> list[list[Observation]]:
    """Observations grouped by pair, both orders together."""
    pairs: dict[frozenset[str], list[Observation]] = {}
    for obs in observations:
        pairs.setdefault(frozenset((obs.first, obs.second)), []).append(obs)
    return list(pairs.values())


def bootstrap_intervals(
    teams: list[str],
    observations: list[Observation],
    *,
    replicas: int = 200,
) -> dict[str, tuple[float, float]]:
    """80% intervals from resampling pairs, both orders kept together."""
    bundles = pair_bundles(observations)
    base = fit(teams, observations)
    start = np.array([base.ratings[team] for team in teams] + [base.gamma])
    rnd = np.random.default_rng(7)
    samples: dict[str, list[float]] = {team: [] for team in teams}
    for _ in range(replicas):
        drawn = [o for _ in bundles for o in bundles[int(rnd.integers(len(bundles)))]]
        replica = fit(teams, drawn, start=start)
        for team in teams:
            samples[team].append(replica.ratings[team])
    return {
        team: (float(np.quantile(values, 0.1)), float(np.quantile(values, 0.9)))
        for team, values in samples.items()
    }
