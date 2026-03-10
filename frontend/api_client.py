from __future__ import annotations

import os
from typing import Any

import requests


API_BASE_URL = os.getenv("API_BASE_URL", "http://localhost:8000")


class APIClient:
    def __init__(self, base_url: str = API_BASE_URL) -> None:
        self.base_url = base_url.rstrip("/")

    def get_models(self) -> dict[str, str]:
        return self._request("GET", "/api/v1/models")["models"]

    def sentiment(self, text: str) -> dict[str, Any]:
        return self._request("POST", "/api/v1/analyze/sentiment", json={"text": text})

    def ner(self, text: str) -> dict[str, Any]:
        return self._request("POST", "/api/v1/analyze/ner", json={"text": text})

    def summarize(self, text: str, min_length: int, max_length: int) -> dict[str, Any]:
        return self._request(
            "POST",
            "/api/v1/analyze/summarize",
            json={"text": text, "min_length": min_length, "max_length": max_length},
        )

    def question_answer(self, question: str, context: str) -> dict[str, Any]:
        return self._request(
            "POST",
            "/api/v1/analyze/question-answer",
            json={"question": question, "context": context},
        )

    def chat(self, prompt: str, max_new_tokens: int, temperature: float) -> dict[str, Any]:
        return self._request(
            "POST",
            "/api/v1/analyze/chat",
            json={
                "prompt": prompt,
                "max_new_tokens": max_new_tokens,
                "temperature": temperature,
            },
        )

    def _request(self, method: str, path: str, **kwargs) -> dict[str, Any]:
        response = requests.request(
            method=method,
            url=f"{self.base_url}{path}",
            timeout=120,
            **kwargs,
        )
        response.raise_for_status()
        return response.json()

