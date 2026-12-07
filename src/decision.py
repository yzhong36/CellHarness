"""Client for the decision model.

A decision model answers questions about a state with probabilities instead of text:
  noul   -> probability that the answer is yes
  choice -> probability of each named option
  score  -> probability of each ordered level
"""

import asyncio

import httpx
from agents import custom_span

from .configs import DECISION_API_KEY, DECISION_API_URL, DECISION_MODEL_NAME, MAX_CONCURRENT_REQUESTS

MAX_QUESTIONS_PER_REQUEST = 64
_ATTEMPTS = 6

# The API key allows a fixed number of parallel requests across all models, so
# every model call in the application takes a slot here first.
api_slots = asyncio.Semaphore(MAX_CONCURRENT_REQUESTS)


def noul(instructions: str) -> dict:
    return {"type": "noul", "instructions": instructions}


def choice(instructions: str, options: dict[str, str]) -> dict:
    """options maps each option id to its description."""
    return {"type": "choice", "instructions": instructions, "criteria": options}


def score(instructions: str, levels: list[str]) -> dict:
    """levels are ordered from lowest to highest."""
    return {"type": "score", "instructions": instructions, "criteria": levels}


def _brief(answer: dict) -> str:
    """One answer in a few words, for the trace. Never fails: the trace must not break a decision."""
    try:
        kind = answer["type"]
        if kind == "noul":
            return f"yes {answer['noul']:.2f}"
        if kind == "score":
            level, probability = top_level(answer)
            return f"{answer['legend'][str(level)][:80]} ({probability:.2f})"
        return f"{answer['choice']} ({answer['confidence']:.2f})"
    except (KeyError, TypeError, ValueError):
        return str(answer)[:120]


def top_level(answer: dict) -> tuple[int, float]:
    """Most probable level of a score answer and its probability."""
    level, probability = max(answer["probabilities"].items(), key=lambda item: item[1])
    return int(level), probability


async def _post(client: httpx.AsyncClient, state: str, questions: dict[str, dict]) -> dict[str, dict]:
    body = {"model": DECISION_MODEL_NAME, "state": state, "questions": questions}
    for attempt in range(_ATTEMPTS):
        try:
            async with api_slots:
                response = await client.post(DECISION_API_URL, json=body)
            if response.status_code != 429 and response.status_code < 500:
                break  # anything else is final; rate limits and server errors are retried
        except httpx.TransportError:
            if attempt == _ATTEMPTS - 1:
                raise
        if attempt < _ATTEMPTS - 1:
            await asyncio.sleep(2 ** attempt)
    if response.status_code != 200:
        raise RuntimeError(f"Decision model request failed ({response.status_code}): {response.text[:500]}")
    return response.json()["answers"]


async def _traced_post(client: httpx.AsyncClient, state: str, questions: dict[str, dict]) -> dict[str, dict]:
    """One decision request as a span of the current trace (a no-op when there is no trace)."""
    with custom_span("Decision", data={
        "state": state[-400:],
        "questions": {key: str(question["instructions"])[:400] for key, question in questions.items()},
    }) as span:
        answers = await _post(client, state, questions)
        span.span_data.data["answers"] = {key: _brief(answer) for key, answer in answers.items()}
        return answers


async def decide(state: str, questions: dict[str, dict]) -> dict[str, dict]:
    """Ask every question about one state. Answers are keyed like the questions."""
    keys = list(questions)
    batches = [keys[i:i + MAX_QUESTIONS_PER_REQUEST] for i in range(0, len(keys), MAX_QUESTIONS_PER_REQUEST)]
    headers = {"Authorization": f"Bearer {DECISION_API_KEY}"}
    async with httpx.AsyncClient(headers=headers, timeout=120) as client:
        results = await asyncio.gather(
            *(_traced_post(client, state, {key: questions[key] for key in batch}) for batch in batches)
        )
    return {key: answer for result in results for key, answer in result.items()}
