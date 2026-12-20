"""Ask Gemini Decision 2 who would win, then fit the answers into ratings.

The model sees anonymous game logs and nothing else: no name, conference,
poll, betting line or third-party rating, and no schedule adjustment, since
judging what a result is worth is the model's job. Raw answers cache in
``.cache/`` by pair, direction, cutoff and prompt hash, so a rerun resumes
instead of repaying. A probit fit turns the probabilities into ratings in
points, with one global position bias fitted jointly and removed.
"""

import hashlib
import json
import math
import os
import time
from dataclasses import dataclass
from http import HTTPStatus
from pathlib import Path
from typing import cast

import httpx
import numpy as np

from college_football_rankings.rankings import SIGMA, Game, games_by_team, teams_in

MODEL = "google/gemini-decision-2"  # free on the AI Studio BYOK tier, so one provider
SEED = 2026
CACHE_DIR = Path(".cache")
# The free tier's 50k tokens per minute binds first, and OpenRouter falls
# back to shared capacity instead of returning 429 when a rolling minute
# overflows. Small batches, paced against the minute, keep that from
# happening; estimates run about 12% under actual.
TOKENS_PER_MINUTE = 42_000
BATCH_TOKENS = 13_000
WINDOW_SECONDS = 60.0
PRIOR_SD = 25.0
WEIGHT = 0.5  # every pair is asked in both orders
EPS = 1e-10

# A legend and nothing more. Calibration is what a decision model sells,
# and listing factors to weigh would plant our judgment inside its own.
# Do not edit the wording: its hash is part of every cache key.
RUBRIC = (
    "Two anonymous FBS teams, same season, FBS-vs-FBS games only. "
    "Header: record, average margin. Game line 'W3 H +14 | opp 8-4, +6.2': "
    "week 3, home, won by 14; that opponent went 8-4 with a +6.2 average "
    "margin in its other games up to the same cutoff, unadjusted. "
    "H home, A away, N neutral, P postseason."
)
QUESTION = "Who would win if they played tomorrow on a neutral field?"

type Pair = tuple[str, str]


def team_states(games: list[Game], *, named: bool = False) -> dict[str, str]:
    """Compact anonymous game log for every team in ``games``."""
    by_team = games_by_team(games)
    states = {}
    for team, schedule in by_team.items():
        lines = []
        for game in schedule:
            opponent = game.opponent_of(team)
            others = [g for g in by_team[opponent] if g.game_id != game.game_id]
            if others:
                wins = sum(1 for g in others if g.margin_for(opponent) > 0)
                average = sum(g.margin_for(opponent) for g in others) / len(others)
                context = f"opp {wins}-{len(others) - wins}, {average:+.1f}"
            else:
                context = "opp 0-0, n/a"
            lines.append(
                f"{game.week_label} {game.venue_for(team)} "
                f"{game.margin_for(team):+d} | {context}"
            )
        wins = sum(1 for g in schedule if g.margin_for(team) > 0)
        average = sum(g.margin_for(team) for g in schedule) / len(schedule)
        label = f"{team}, " if named else ""
        header = f"({label}{wins}-{len(schedule) - wins}, {average:+.1f} pts/game)"
        states[team] = header + "\n" + "\n".join(lines)
    return states


def instructions(first_state: str, second_state: str) -> str:
    """One pairwise question, identical in shape for both teams."""
    return f"Team A {first_state}\n\nTeam B {second_state}\n\n{QUESTION}"


@dataclass(frozen=True)
class Observation:
    """One ordered answer: ``first`` beats ``second`` with ``probability``."""

    first: str
    second: str
    probability: float


class DecisionClient:
    """Cached, batched, paced access to the decisions API."""

    def __init__(self, cutoff: str, cache_dir: Path = CACHE_DIR) -> None:
        """Load any answers for ``cutoff``'s model already on disk."""
        self.cutoff = cutoff
        self.cache_path = cache_dir / f"{MODEL.replace('/', '_')}.jsonl"
        self.cache: dict[str, dict[str, object]] = {}
        self.refusals = 0
        self.sent: list[tuple[float, int]] = []
        if self.cache_path.exists():
            for line in self.cache_path.read_text().splitlines():
                record = json.loads(line)
                if isinstance(record, dict):
                    self.cache[str(record["key"])] = record

    def cache_key(self, first: str, second: str, prompt: str) -> str:
        """Cache key for one ordered question."""
        digest = hashlib.sha256((RUBRIC + "\n" + prompt).encode()).hexdigest()[:16]
        return f"{MODEL}|{self.cutoff}|{first}|{second}|{digest}"

    def ask(self, pairs: list[Pair], states: dict[str, str]) -> list[Observation]:
        """Ask every pair in both orders, serving repeats from cache."""
        wanted = []
        for first, second in pairs:
            for a, b in ((first, second), (second, first)):
                prompt = instructions(states[a], states[b])
                wanted.append((a, b, prompt, self.cache_key(a, b, prompt)))
        missing = [item for item in wanted if item[3] not in self.cache]
        for batch in _batches(missing):
            self._send(batch)
        observations = []
        for a, b, _prompt, key in wanted:
            probability = _probability(self.cache[key].get("answer"))
            if probability is None:
                self.refusals += 1
            else:
                observations.append(Observation(a, b, probability))
        return observations

    def _pace(self, estimated: int) -> None:
        """Wait until this batch fits inside the rolling minute."""
        while True:
            now = time.monotonic()
            self.sent = [(t, n) for t, n in self.sent if now - t < WINDOW_SECONDS]
            used = sum(n for _t, n in self.sent)
            if not self.sent or used + estimated <= TOKENS_PER_MINUTE:
                return
            time.sleep(WINDOW_SECONDS - (now - self.sent[0][0]) + 0.5)

    def _send(self, batch: list[tuple[str, str, str, str]]) -> None:
        api_key = os.environ.get("OPENROUTER_API_KEY", "")
        if not api_key:
            msg = "OPENROUTER_API_KEY is not set"
            raise RuntimeError(msg)
        keys = [f"p{position:04d}" for position in range(len(batch))]
        payload: dict[str, object] = {
            "model": MODEL,
            "state": RUBRIC,
            "provider": {"only": ["google-ai-studio"]},
            "questions": {
                key: {
                    "type": "choice",
                    "instructions": item[2],
                    "criteria": {"a": "Team A wins", "b": "Team B wins"},
                }
                for key, item in zip(keys, batch, strict=True)
            },
        }
        self._pace(sum(_tokens(item[2]) + _tokens(RUBRIC) for item in batch))
        started = time.monotonic()
        response = _post(payload, api_key)
        usage = response.get("usage")
        usage = usage if isinstance(usage, dict) else {}
        if usage.get("is_byok") is False:
            msg = "Gemini answered outside the BYOK free tier; aborting"
            raise RuntimeError(msg)
        answers = response.get("answers")
        if not isinstance(answers, dict):
            msg = f"decisions response has no answers map: {str(response)[:300]}"
            raise TypeError(msg)
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        with self.cache_path.open("a") as handle:
            for key, (a, b, _prompt, cache_key) in zip(keys, batch, strict=True):
                record = {
                    "key": cache_key,
                    "model": MODEL,
                    "cutoff": self.cutoff,
                    "first": a,
                    "second": b,
                    "answer": answers.get(key),
                    "usage": usage,
                    "request_id": response.get("id"),
                }
                handle.write(json.dumps(record) + "\n")
                self.cache[cache_key] = record
        tokens = usage.get("prompt_tokens") or usage.get("input_tokens") or 0
        self.sent.append(
            (started, int(tokens) if isinstance(tokens, (int, float)) else 0)
        )


def _tokens(text: str) -> int:
    """Rough token count, deliberately pessimistic for batching."""
    return len(text) // 3 + 40


def _batches(
    items: list[tuple[str, str, str, str]],
) -> list[list[tuple[str, str, str, str]]]:
    """Split questions into batches under the token budget."""
    batches: list[list[tuple[str, str, str, str]]] = []
    current: list[tuple[str, str, str, str]] = []
    used = 0
    for item in items:
        cost = _tokens(item[2]) + _tokens(RUBRIC)  # rubric billed per question
        if current and used + cost > BATCH_TOKENS:
            batches.append(current)
            current = []
            used = 0
        current.append(item)
        used += cost
    if current:
        batches.append(current)
    return batches


def _post(payload: dict[str, object], api_key: str) -> dict[str, object]:
    """POST one batch, backing off on rate limits."""
    delay = 20.0
    for _attempt in range(6):
        response = httpx.post(
            "https://openrouter.ai/api/v1/decisions",
            json=payload,
            headers={"Authorization": f"Bearer {api_key}"},
            timeout=300.0,
        )
        if response.status_code == HTTPStatus.TOO_MANY_REQUESTS:
            time.sleep(delay)
            delay = min(delay * 2, 180.0)
            continue
        response.raise_for_status()
        result = response.json()
        if not isinstance(result, dict):
            msg = "decisions response is not an object"
            raise TypeError(msg)
        return cast("dict[str, object]", result)
    msg = "decisions API kept returning 429"
    raise RuntimeError(msg)


def _probability(answer: object) -> float | None:
    """Probability that option ``a`` wins, or ``None`` on a refusal."""
    if not isinstance(answer, dict) or answer.get("type") == "refusal":
        return None
    probabilities = answer.get("probabilities")
    if not isinstance(probabilities, dict):
        return None
    a, b = probabilities.get("a"), probabilities.get("b")
    if not isinstance(a, (int, float)) or not isinstance(b, (int, float)):
        return None
    total = float(a) + float(b)
    return float(a) / total if total > 0 else None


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


def _canonical(first: str, second: str) -> Pair:
    return (first, second) if first < second else (second, first)


def random_matching(
    teams: list[str], used: set[Pair], rnd: np.random.Generator
) -> list[Pair]:
    """One random round of pairings, avoiding pairs already asked."""
    pairs: list[Pair] = []
    for _ in range(200):
        order = [teams[i] for i in rnd.permutation(len(teams))]
        pairs = []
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
    ratings: dict[str, float], used: set[Pair], rnd: np.random.Generator
) -> list[Pair]:
    """One round pairing close ratings, avoiding pairs already asked."""
    teams = list(ratings)
    candidates = [
        _canonical(first, second)
        for position, first in enumerate(teams)
        for second in teams[position + 1 :]
        if _canonical(first, second) not in used
    ]
    best: list[Pair] = []
    for attempt in range(60):
        jitter = 0.0 if attempt == 0 else 2.0 * attempt  # escape dead ends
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


@dataclass(frozen=True)
class Ranking:
    """A fitted ranking with everything needed to audit it."""

    teams: list[str]
    fit: Fit
    observations: list[Observation]
    waves: list[int]
    refusals: int


def rank(
    games: list[Game],
    cutoff: str,
    *,
    random_rounds: int = 6,
    swiss_waves: tuple[int, ...] = (3, 3),
    named: bool = False,
) -> Ranking:
    """Rank every team in ``games``: random anchors first, then Swiss rounds.

    Nothing seeds the graph, not a third-party rating and not the iterative
    algorithm either. The default shape is degree 12, which the subsampling
    check showed is enough; the published ranking used degree 20.
    """
    teams = teams_in(games)
    states = team_states(games, named=named)
    client = DecisionClient(cutoff)
    rnd = np.random.default_rng(SEED)
    used: set[Pair] = set()
    observations: list[Observation] = []
    waves: list[int] = []

    def play(rounds: list[list[Pair]]) -> None:
        pairs = [pair for one_round in rounds for pair in one_round]
        used.update(pairs)
        observations.extend(client.ask(pairs, states))
        waves.append(len(pairs))

    def rounds(count: int, ratings: dict[str, float] | None) -> list[list[Pair]]:
        pending: set[Pair] = set()
        built = []
        for _ in range(count):
            one = (
                random_matching(teams, used | pending, rnd)
                if ratings is None
                else swiss_matching(ratings, used | pending, rnd)
            )
            pending.update(one)
            built.append(one)
        return built

    play(rounds(random_rounds, None))
    for wave_size in swiss_waves:
        play(rounds(wave_size, fit(teams, observations).ratings))
    return Ranking(
        teams=teams,
        fit=fit(teams, observations),
        observations=observations,
        waves=waves,
        refusals=client.refusals,
    )
