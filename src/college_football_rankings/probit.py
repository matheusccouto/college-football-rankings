"""Turn pairwise win probabilities into ratings in points.

This is bookkeeping, not judgment. The decision model says how often team
``i`` would beat team ``j`` on a neutral field. We fit the ratings that
best explain those answers under a probit link (Thurstone-Mosteller, or
Bradley-Terry with a normal instead of a logistic):

    q_ij = Phi((r_i - r_j + gamma) / 15.5)

Ratings live in points, so a rating difference is a neutral-field spread
and zero, after recentering, is an average FBS team. ``gamma`` is one
global position bias in points, added to whichever team the question listed
first. Every pair is asked in both orders because that bias is large in LLM
judges (Zheng et al. 2023), and fitting it jointly absorbs its mean.

The loss is convex, so plain Newton steps with a backtracking line search
converge in a handful of iterations. No scipy needed; ``math.erf`` is Phi.
"""

import math
from dataclasses import dataclass

import numpy as np

# Empirical standard deviation of college football margin given the spread.
# Sides & Harvill (arXiv:2212.08116) measure about 15.35 points in 2021;
# 15.5 rounds that. NFL constants near 13.5 do not transfer.
SIGMA = 15.5
PRIOR_SD = 25.0
# Home field is worth roughly 2 to 3 points in modern college football.
# We fix 2.5 for every method, so the comparison never hinges on it.
HOME_FIELD = 2.5
OBSERVATION_WEIGHT = 0.5
_EPS = 1e-10
_TOLERANCE = 1e-10


def phi(z: float) -> float:
    """Return the standard normal CDF."""
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def win_probability(rating_diff: float) -> float:
    """Win probability implied by a spread in points."""
    return phi(rating_diff / SIGMA)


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


def _design(
    teams: list[str],
    observations: list[Observation],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    index = {team: position for position, team in enumerate(teams)}
    columns = np.array(
        [[index[obs.first], index[obs.second], len(teams)] for obs in observations],
        dtype=int,
    )
    coefficients = np.tile(np.array([1.0, -1.0, 1.0]) / SIGMA, (len(observations), 1))
    probabilities = np.array([obs.probability for obs in observations], dtype=float)
    return columns, coefficients, np.clip(probabilities, 0.0, 1.0)


def _loss(
    params: np.ndarray,
    columns: np.ndarray,
    coefficients: np.ndarray,
    probabilities: np.ndarray,
    n_teams: int,
) -> float:
    z = np.sum(coefficients * params[columns], axis=1)
    q = np.clip([phi(float(value)) for value in z], _EPS, 1 - _EPS)
    cross_entropy = -probabilities * np.log(q) - (1 - probabilities) * np.log(1 - q)
    prior = float(np.sum(params[:n_teams] ** 2)) / (2 * PRIOR_SD**2)
    return float(OBSERVATION_WEIGHT * np.sum(cross_entropy) + prior)


def fit(
    teams: list[str],
    observations: list[Observation],
    *,
    start: np.ndarray | None = None,
) -> Fit:
    """Fit ratings and the position bias to ordered pairwise answers."""
    if not observations:
        msg = "no observations to fit"
        raise ValueError(msg)
    n = len(teams)
    columns, coefficients, probabilities = _design(teams, observations)
    params = np.zeros(n + 1) if start is None else start.copy()
    loss = _loss(params, columns, coefficients, probabilities, n)

    for _ in range(100):
        z = np.clip(np.sum(coefficients * params[columns], axis=1), -8.0, 8.0)
        q = np.clip([phi(float(value)) for value in z], _EPS, 1 - _EPS)
        density = np.exp(-0.5 * z**2) / math.sqrt(2 * math.pi)
        ratio = density / (q * (1 - q))
        gradient_z = OBSERVATION_WEIGHT * ratio * (q - probabilities)
        ratio_prime = ratio * (-z - density * (1 - 2 * q) / (q * (1 - q)))
        hessian_z = OBSERVATION_WEIGHT * (
            ratio_prime * (q - probabilities) + ratio * density
        )
        hessian_z = np.maximum(hessian_z, 0.0)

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
        scale = 1.0
        candidate_loss = loss
        while scale > _TOLERANCE:
            candidate = params - scale * step
            candidate_loss = _loss(candidate, columns, coefficients, probabilities, n)
            if candidate_loss <= loss:
                break
            scale /= 2
        moved = float(np.max(np.abs(scale * step)))
        params, loss = params - scale * step, min(loss, candidate_loss)
        if moved < _TOLERANCE:
            break

    ratings = params[:n] - np.mean(params[:n])
    z = np.sum(coefficients * params[columns], axis=1)
    fitted = np.array([phi(float(value)) for value in z])
    return Fit(
        ratings={team: float(ratings[i]) for i, team in enumerate(teams)},
        gamma=float(params[n]),
        residual_mae=float(np.mean(np.abs(probabilities - fitted))),
        order_inconsistency=order_inconsistency(observations),
        n_pairs=len({frozenset((obs.first, obs.second)) for obs in observations}),
        n_observations=len(observations),
    )


def order_inconsistency(observations: list[Observation]) -> float:
    """Mean ``|p_AB + p_BA - 1|`` over pairs asked in both orders."""
    by_direction = {(obs.first, obs.second): obs.probability for obs in observations}
    gaps = [
        abs(probability + by_direction[second, first] - 1.0)
        for (first, second), probability in by_direction.items()
        if first < second and (second, first) in by_direction
    ]
    return sum(gaps) / len(gaps) if gaps else 0.0


def bootstrap_intervals(
    teams: list[str],
    observations: list[Observation],
    *,
    replicas: int = 200,
    seed: int = 7,
) -> dict[str, tuple[float, float]]:
    """80% intervals from resampling pairs, both orders kept together."""
    pairs: dict[frozenset[str], list[Observation]] = {}
    for obs in observations:
        pairs.setdefault(frozenset((obs.first, obs.second)), []).append(obs)
    bundles = list(pairs.values())
    base = fit(teams, observations)
    start = np.array([base.ratings[team] for team in teams] + [base.gamma])
    rnd = np.random.default_rng(seed)
    samples: dict[str, list[float]] = {team: [] for team in teams}
    for _ in range(replicas):
        drawn = [
            obs for _ in bundles for obs in bundles[int(rnd.integers(len(bundles)))]
        ]
        replica = fit(teams, drawn, start=start)
        for team in teams:
            samples[team].append(replica.ratings[team])
    return {
        team: (
            float(np.quantile(values, 0.1)),
            float(np.quantile(values, 0.9)),
        )
        for team, values in samples.items()
    }


Pair = tuple[str, str]


def _canonical(first: str, second: str) -> Pair:
    return (first, second) if first < second else (second, first)


def random_matching(
    teams: list[str], used: set[Pair], rnd: np.random.Generator
) -> list[Pair]:
    """One random round of pairings, avoiding pairs already asked."""
    for _ in range(200):
        order = [teams[i] for i in rnd.permutation(len(teams))]
        pairs: list[Pair] = []
        taken: set[str] = set()
        for team in order:
            if team in taken:
                continue
            partner = next(
                (
                    other
                    for other in order
                    if other != team
                    and other not in taken
                    and _canonical(team, other) not in used
                ),
                None,
            )
            if partner is not None:
                pairs.append(_canonical(team, partner))
                taken |= {team, partner}
        if len(taken) >= len(teams) - 1:
            return pairs
    return pairs


def swiss_matching(
    ratings: dict[str, float],
    used: set[Pair],
    rnd: np.random.Generator,
) -> list[Pair]:
    """One round pairing close ratings, avoiding pairs already asked.

    Greedy over candidate pairs sorted by rating gap, with a little jitter
    on retries so a dead end does not leave teams unmatched.
    """
    teams = list(ratings)
    candidates = [
        _canonical(first, second)
        for position, first in enumerate(teams)
        for second in teams[position + 1 :]
        if _canonical(first, second) not in used
    ]
    best: list[Pair] = []
    for attempt in range(60):
        jitter = 0.0 if attempt == 0 else 2.0 * attempt
        ordered = sorted(
            candidates,
            key=lambda pair: (
                abs(ratings[pair[0]] - ratings[pair[1]]) + float(rnd.uniform(0, jitter))
            ),
        )
        pairs: list[Pair] = []
        taken: set[str] = set()
        for pair in ordered:
            if pair[0] not in taken and pair[1] not in taken:
                pairs.append(pair)
                taken |= set(pair)
        if len(pairs) > len(best):
            best = pairs
        if len(taken) >= len(teams) - 1:
            return pairs
    return best
