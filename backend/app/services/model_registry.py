from __future__ import annotations

from typing import Any

import torch
from transformers import (
    AutoModelForCausalLM,
    AutoModelForQuestionAnswering,
    AutoModelForSeq2SeqLM,
    AutoModelForSequenceClassification,
    AutoModelForTokenClassification,
    AutoTokenizer,
    pipeline,
)

from backend.app.core.config import Settings, get_settings


class ModelRegistry:
    """Lazily initializes and caches transformer pipelines."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.device = 0 if torch.cuda.is_available() else -1
        self._cache: dict[str, Any] = {}

    def list_models(self) -> dict[str, str]:
        return {
            "sentiment": self.settings.sentiment_model_name,
            "ner": self.settings.ner_model_name,
            "summarization": self.settings.summarization_model_name,
            "qa": self.settings.qa_model_name,
            "chatbot": self.settings.chatbot_model_name,
        }

    def get_sentiment_pipeline(self):
        return self._get_or_create(
            "sentiment",
            lambda: pipeline(
                "sentiment-analysis",
                model=self.settings.sentiment_model_name,
                tokenizer=self.settings.sentiment_model_name,
                device=self.device,
            ),
        )

    def get_ner_pipeline(self):
        return self._get_or_create(
            "ner",
            lambda: pipeline(
                "ner",
                model=self.settings.ner_model_name,
                tokenizer=self.settings.ner_model_name,
                aggregation_strategy="simple",
                device=self.device,
            ),
        )

    def get_summarization_pipeline(self):
        def factory():
            tokenizer = AutoTokenizer.from_pretrained(self.settings.summarization_model_name)
            model = AutoModelForSeq2SeqLM.from_pretrained(self.settings.summarization_model_name)
            return pipeline(
                "summarization",
                model=model,
                tokenizer=tokenizer,
                device=self.device,
            )

        return self._get_or_create("summarization", factory)

    def get_qa_pipeline(self):
        def factory():
            tokenizer = AutoTokenizer.from_pretrained(self.settings.qa_model_name)
            model = AutoModelForQuestionAnswering.from_pretrained(self.settings.qa_model_name)
            return pipeline(
                "question-answering",
                model=model,
                tokenizer=tokenizer,
                device=self.device,
            )

        return self._get_or_create("qa", factory)

    def get_chatbot_pipeline(self):
        def factory():
            tokenizer = AutoTokenizer.from_pretrained(self.settings.chatbot_model_name)
            if tokenizer.pad_token is None:
                tokenizer.pad_token = tokenizer.eos_token
            model = AutoModelForCausalLM.from_pretrained(self.settings.chatbot_model_name)
            return pipeline(
                "text-generation",
                model=model,
                tokenizer=tokenizer,
                device=self.device,
            )

        return self._get_or_create("chatbot", factory)

    def get_sequence_classification_model(self):
        return AutoModelForSequenceClassification.from_pretrained(self.settings.sentiment_model_name)

    def get_token_classification_model(self):
        return AutoModelForTokenClassification.from_pretrained(self.settings.ner_model_name)

    def _get_or_create(self, key: str, factory):
        if key not in self._cache:
            self._cache[key] = factory()
        return self._cache[key]


_model_registry: ModelRegistry | None = None


def get_model_registry() -> ModelRegistry:
    global _model_registry
    if _model_registry is None:
        _model_registry = ModelRegistry(get_settings())
    return _model_registry

