"""Minimal OpenAI-compatible chat client. Returns None on any failure so callers can fall back."""
from __future__ import annotations

import json
import logging

import httpx

from . import config

log = logging.getLogger(__name__)


class LLMClient:
    @property
    def available(self) -> bool:
        return bool(config.LLM_BASE_URL and config.LLM_MODEL)

    def chat_json(self, system: str, user: str) -> dict | None:
        if not self.available:
            return None
        headers = {"Authorization": f"Bearer {config.LLM_API_KEY}"} if config.LLM_API_KEY else {}
        body = {
            "model": config.LLM_MODEL,
            "temperature": 0,
            "response_format": {"type": "json_object"},
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
        }
        try:
            r = httpx.post(
                config.LLM_BASE_URL.rstrip("/") + "/chat/completions",
                headers=headers, json=body, timeout=config.LLM_TIMEOUT_S,
            )
            r.raise_for_status()
            return json.loads(r.json()["choices"][0]["message"]["content"])
        except (httpx.HTTPError, KeyError, ValueError) as e:
            log.warning("LLM call failed (%s); using rule-based fallback", type(e).__name__)
            return None
