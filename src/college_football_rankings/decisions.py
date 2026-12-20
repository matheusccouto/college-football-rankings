"""Ask a decision model who would win, one anonymous pair at a time.

The model sees facts and nothing else: no name, no conference, no poll, no
betting line, no third-party rating. A name carries a reputation prior, and
this project exists to rank without one. What it does see is each game up to
the cutoff plus the opponent's raw record and average margin in their other
games. Aggregating facts like that is bookkeeping. Adjusting for schedule
strength here would let an algorithm decide before the model ever looks, so
judging what a result is worth stays with the model.

Every raw answer lands in a JSONL cache keyed by model, pair, direction,
cutoff and a hash of the exact prompt. Reruns resume instead of repaying.
"""

import hashlib
import json
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import cast

import httpx

from college_football_rankings.data import Game, games_by_team
from college_football_rankings.probit import Observation, Pair

API_URL = "https://openrouter.ai/api/v1/decisions"
# One model, on purpose: Gemini Decision 2 runs free on the AI Studio
# BYOK tier, so there is no second provider to abstract over.
MODEL = "google/gemini-decision-2"
DEFAULT_CACHE_DIR = Path(".cache")

# The free tier allows 50k tokens per minute, which binds harder than the
# request window does. Pacing tracks a rolling minute rather than the last
# batch alone: two 38k batches a minute apart in start time still put 76k
# inside one window, and OpenRouter quietly falls back to shared capacity
# instead of returning 429. The is_byok check catches that, but pacing
# should keep it from happening.
TOKENS_PER_MINUTE = 42_000  # estimates run about 12% under actual
# Small batches, or one batch plus the next estimate overshoots the
# rolling minute and the client idles through the rest of it.
BATCH_TOKENS = 13_000
WINDOW_SECONDS = 60.0

# A legend and nothing more. Calibration is what a decision model sells,
# and listing factors to weigh would plant our judgment inside its own.
RUBRIC = (
    "Two anonymous FBS teams, same season, FBS-vs-FBS games only. "
    "Header: record, average margin. Game line 'W3 H +14 | opp 8-4, +6.2': "
    "week 3, home, won by 14; that opponent went 8-4 with a +6.2 average "
    "margin in its other games up to the same cutoff, unadjusted. "
    "H home, A away, N neutral, P postseason."
)
QUESTION = "Who would win if they played tomorrow on a neutral field?"


def team_state(
    team: str,
    by_team: dict[str, list[Game]],
    *,
    named: bool = False,
) -> str:
    """Compact anonymous game log for one team."""
    schedule = by_team[team]
    wins = sum(1 for game in schedule if game.margin_for(team) > 0)
    average = sum(game.margin_for(team) for game in schedule) / len(schedule)
    lines = []
    for game in schedule:
        opponent = game.opponent_of(team)
        others = [other for other in by_team[opponent] if other.game_id != game.game_id]
        if others:
            opp_wins = sum(1 for other in others if other.margin_for(opponent) > 0)
            opp_average = sum(other.margin_for(opponent) for other in others) / len(
                others,
            )
            context = f"opp {opp_wins}-{len(others) - opp_wins}, {opp_average:+.1f}"
        else:
            context = "opp 0-0, n/a"
        lines.append(
            f"{game.week_label} {game.venue_for(team)} "
            f"{game.margin_for(team):+d} | {context}",
        )
    label = f"{team}, " if named else ""
    header = f"({label}{wins}-{len(schedule) - wins}, {average:+.1f} pts/game)"
    return header + "\n" + "\n".join(lines)


def team_states(games: list[Game], *, named: bool = False) -> dict[str, str]:
    """Anonymous state for every team in ``games``."""
    by_team = games_by_team(games)
    return {team: team_state(team, by_team, named=named) for team in by_team}


def instructions(first_state: str, second_state: str) -> str:
    """One pairwise question, identical in shape for both teams."""
    return f"Team A {first_state}\n\nTeam B {second_state}\n\n{QUESTION}"


def estimate_tokens(text: str) -> int:
    """Rough token count, deliberately pessimistic for batching."""
    return len(text) // 3 + 40


@dataclass
class DecisionClient:
    """Cached, batched, paced access to one decision model."""

    cutoff: str
    model: str = MODEL
    cache_dir: Path = DEFAULT_CACHE_DIR
    cache: dict[str, dict[str, object]] = field(default_factory=dict)
    requests: int = 0
    prompt_tokens: int = 0
    cost: float = 0.0
    refusals: int = 0
    cached_answers: int = 0
    seconds: float = 0.0
    sent: list[tuple[float, int]] = field(default_factory=list)

    @property
    def cache_path(self) -> Path:
        """One JSONL file per model, so models can run side by side."""
        return self.cache_dir / f"{self.model.replace('/', '_')}.jsonl"

    def __post_init__(self) -> None:
        """Load any answers already on disk."""
        if self.cache_path.exists():
            for line in self.cache_path.read_text().splitlines():
                record = json.loads(line)
                if isinstance(record, dict):
                    self.cache[str(record["key"])] = record

    def cache_key(self, first: str, second: str, prompt: str) -> str:
        """Return the cache key for one ordered question."""
        digest = hashlib.sha256((RUBRIC + "\n" + prompt).encode()).hexdigest()[:16]
        return f"{self.model}|{self.cutoff}|{first}|{second}|{digest}"

    def _append(self, record: dict[str, object]) -> None:
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        with self.cache_path.open("a") as handle:
            handle.write(json.dumps(record) + "\n")
        self.cache[str(record["key"])] = record

    def ask(self, pairs: list[Pair], states: dict[str, str]) -> list[Observation]:
        """Ask every pair in both orders, serving repeats from cache."""
        wanted: list[tuple[str, str, str, str]] = []
        for first, second in pairs:
            for a, b in ((first, second), (second, first)):
                prompt = instructions(states[a], states[b])
                wanted.append((a, b, prompt, self.cache_key(a, b, prompt)))
        missing = [item for item in wanted if item[3] not in self.cache]
        self.cached_answers += len(wanted) - len(missing)
        for batch in self._batches(missing):
            self._send(batch)
        observations = []
        for a, b, _prompt, key in wanted:
            answer = self.cache[key].get("answer")
            probability = _probability(answer)
            if probability is None:
                self.refusals += 1
                continue
            observations.append(Observation(a, b, probability))
        return observations

    def _batches(
        self,
        items: list[tuple[str, str, str, str]],
    ) -> list[list[tuple[str, str, str, str]]]:
        budget = BATCH_TOKENS
        overhead = estimate_tokens(RUBRIC)  # billed once per question, per the pilot
        batches: list[list[tuple[str, str, str, str]]] = []
        current: list[tuple[str, str, str, str]] = []
        used = 0
        for item in items:
            cost = estimate_tokens(item[2]) + overhead
            if current and used + cost > budget:
                batches.append(current)
                current = []
                used = 0
            current.append(item)
            used += cost
        if current:
            batches.append(current)
        return batches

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
            "model": self.model,
            "state": RUBRIC,
            "questions": {
                key: {
                    "type": "choice",
                    "instructions": item[2],
                    "criteria": {"a": "Team A wins", "b": "Team B wins"},
                }
                for key, item in zip(keys, batch, strict=True)
            },
        }
        payload["provider"] = {"only": ["google-ai-studio"]}

        self._pace(
            sum(estimate_tokens(item[2]) for item in batch)
            + len(batch) * estimate_tokens(RUBRIC)
        )
        started = time.monotonic()
        response = self._post(payload, api_key)
        elapsed = time.monotonic() - started
        self.seconds += elapsed
        self.requests += 1

        usage = response.get("usage")
        usage = usage if isinstance(usage, dict) else {}
        if usage.get("is_byok") is False:
            msg = (
                "Gemini answered outside the BYOK free tier; "
                "aborting before it bills credits"
            )
            raise RuntimeError(msg)
        tokens = usage.get("prompt_tokens") or usage.get("input_tokens") or 0
        tokens = int(tokens) if isinstance(tokens, (int, float)) else 0
        self.prompt_tokens += tokens
        cost = usage.get("cost")
        self.cost += float(cost) if isinstance(cost, (int, float)) else 0.0

        answers = response.get("answers")
        if not isinstance(answers, dict):
            msg = f"decisions response has no answers map: {str(response)[:300]}"
            raise TypeError(msg)
        for key, (a, b, _prompt, cache_key) in zip(keys, batch, strict=True):
            self._append(
                {
                    "key": cache_key,
                    "model": self.model,
                    "cutoff": self.cutoff,
                    "first": a,
                    "second": b,
                    "answer": answers.get(key),
                    "usage": usage,
                    "request_id": response.get("id"),
                },
            )

        self.sent.append((started, tokens))

    def _post(self, payload: dict[str, object], api_key: str) -> dict[str, object]:
        delay = 20.0
        for _attempt in range(6):
            response = httpx.post(
                API_URL,
                json=payload,
                headers={"Authorization": f"Bearer {api_key}"},
                timeout=300.0,
            )
            if response.status_code == 429:  # noqa: PLR2004 - HTTP status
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


def cached_usage(cache_dir: Path = DEFAULT_CACHE_DIR) -> dict[str, dict[str, float]]:
    """Real tokens and cost per model, counting each request once."""
    totals: dict[str, dict[str, float]] = {}
    seen: set[str] = set()
    if not cache_dir.exists():
        return totals
    lines = [
        line
        for path in sorted(cache_dir.glob("*.jsonl"))
        for line in path.read_text().splitlines()
    ]
    for line in lines:
        record = json.loads(line)
        request_id = str(record.get("request_id"))
        if request_id in seen:
            continue
        seen.add(request_id)
        usage = record.get("usage") or {}
        entry = totals.setdefault(
            str(record["model"]),
            {"requests": 0.0, "prompt_tokens": 0.0, "cost": 0.0},
        )
        entry["requests"] += 1
        entry["prompt_tokens"] += float(
            usage.get("prompt_tokens") or usage.get("input_tokens") or 0,
        )
        entry["cost"] += float(usage.get("cost") or 0)
    return totals


def cached_usage_for(
    model: str,
    cutoff: str,
    cache_dir: Path = DEFAULT_CACHE_DIR,
) -> dict[str, float]:
    """Real requests, tokens and cost for one cutoff, cache hits included.

    A resumed run makes few new requests, so counting only its own traffic
    would understate what the ranking cost to produce.
    """
    path = cache_dir / f"{model.replace('/', '_')}.jsonl"
    totals = {"requests": 0.0, "prompt_tokens": 0.0, "cost": 0.0}
    if not path.exists():
        return totals
    seen: set[str] = set()
    for line in path.read_text().splitlines():
        record = json.loads(line)
        if record.get("cutoff") != cutoff:
            continue
        request_id = str(record.get("request_id"))
        if request_id in seen:
            continue
        seen.add(request_id)
        usage = record.get("usage") or {}
        totals["requests"] += 1
        totals["prompt_tokens"] += float(
            usage.get("prompt_tokens") or usage.get("input_tokens") or 0,
        )
        totals["cost"] += float(usage.get("cost") or 0)
    return totals
