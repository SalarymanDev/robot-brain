"""Optional strictly-local small-LLM 'Broca's / Wernicke's area' speech peripheral."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from urllib.parse import urlparse

import httpx

from robot_brain.schemas.cortex import CortexTickOutput
from robot_brain.schemas.modulation import NeuromodulatorState

_LOCAL_HOSTS = frozenset({"127.0.0.1", "localhost", "::1", "0.0.0.0"})
_TEACH_RE = re.compile(
    r"(?:this is|that is|meet|call this|remember this as)\s+"
    r"(?:my\s+|a\s+|an\s+|the\s+)?([a-zA-Z0-9 _-]{2,32})",
    re.IGNORECASE,
)


def extract_taught_label(transcript: str | None) -> str | None:
    """Lightweight deterministic parser for teaching phrases like 'this is my red mug'."""
    if not transcript:
        return None
    m = _TEACH_RE.search(transcript.strip())
    if not m:
        return None
    label = m.group(1).strip(" .!?,;:")
    return label or None


@dataclass(frozen=True)
class BrocaResponse:
    utterance: str
    learned_label: str | None = None


class LocalBrocaClient:
    """Local-only OpenAI-compatible client (llama.cpp / Ollama / MLX). Never calls cloud APIs."""

    def __init__(
        self,
        *,
        base_url: str = "http://127.0.0.1:11434/v1",
        model: str = "qwen2.5:1.5b",
        allow_remote: bool = False,
        timeout_s: float = 15.0,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        parsed = urlparse(base_url)
        host = (parsed.hostname or "").lower()
        if not allow_remote and host not in _LOCAL_HOSTS:
            raise ValueError(
                f"Refusing non-local LLM endpoint {base_url!r}. "
                "Robot Brain is strictly local-first (pass allow_remote=True only intentionally)."
            )
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout_s = timeout_s
        self._client = http_client

    async def respond(
        self,
        *,
        user_transcript: str | None,
        cortex_out: CortexTickOutput | None,
        neuromodulators: NeuromodulatorState,
    ) -> BrocaResponse:
        """Asynchronously query the local LLM without blocking the fast cortical loop."""
        heuristic_label = extract_taught_label(user_transcript)
        system_prompt = (
            "You are the concise speech center of LOOI, a tiny curious desk robot. "
            'Reply with JSON: {"utterance": "<1 short sentence>", "learned_label": null or string}.'
        )
        context = {
            "user_said": user_transcript,
            "recalled_label": cortex_out.recalled_label if cortex_out else None,
            "loop_depth": cortex_out.loop_depth if cortex_out else 1,
            "valence": round(neuromodulators.valence, 2),
            "surprise": round(neuromodulators.surprise, 2),
            "curiosity_boredom": round(neuromodulators.curiosity_boredom, 2),
        }
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": json.dumps(context)},
            ],
            "temperature": 0.4,
            "max_tokens": 96,
        }

        owns_client = self._client is None
        client = self._client or httpx.AsyncClient(timeout=self.timeout_s)
        try:
            resp = await client.post(f"{self.base_url}/chat/completions", json=payload)
            resp.raise_for_status()
            data = resp.json()
            content = str(data["choices"][0]["message"]["content"]).strip()
            try:
                parsed = json.loads(content)
                utterance = str(parsed.get("utterance", content)).strip()
                lbl = parsed.get("learned_label") or heuristic_label
                return BrocaResponse(
                    utterance=utterance,
                    learned_label=str(lbl).strip() if lbl else None,
                )
            except json.JSONDecodeError:
                return BrocaResponse(utterance=content, learned_label=heuristic_label)
        except Exception:
            fallback = (
                f"Got it, I'll remember {heuristic_label}!"
                if heuristic_label
                else "Hmm, I'm still warming up my voice."
            )
            return BrocaResponse(utterance=fallback, learned_label=heuristic_label)
        finally:
            if owns_client:
                await client.aclose()
