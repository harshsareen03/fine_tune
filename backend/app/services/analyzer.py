from __future__ import annotations

from functools import lru_cache

from fastapi import HTTPException

from backend.app.core.config import Settings, get_settings
from backend.app.models.schemas import (
    ChatResponse,
    Entity,
    NERResponse,
    QAResponse,
    SentimentResponse,
    SentimentResult,
    SummarizationResponse,
)
from backend.app.services.model_registry import ModelRegistry, get_model_registry


class NLPAnalyzer:
    def __init__(self, settings: Settings, model_registry: ModelRegistry) -> None:
        self.settings = settings
        self.model_registry = model_registry

    def sentiment(self, text: str) -> SentimentResponse:
        self._validate_input(text)
        prediction = self.model_registry.get_sentiment_pipeline()(text)[0]
        return SentimentResponse(
            text=text,
            result=SentimentResult(label=prediction["label"], score=float(prediction["score"])),
        )

    def ner(self, text: str) -> NERResponse:
        self._validate_input(text)
        entities = self.model_registry.get_ner_pipeline()(text)
        return NERResponse(
            text=text,
            entities=[
                Entity(
                    word=entity["word"],
                    entity_group=entity["entity_group"],
                    score=float(entity["score"]),
                    start=int(entity["start"]),
                    end=int(entity["end"]),
                )
                for entity in entities
            ],
        )

    def summarize(self, text: str, max_length: int, min_length: int) -> SummarizationResponse:
        self._validate_input(text)
        summary = self.model_registry.get_summarization_pipeline()(
            text,
            max_length=max_length,
            min_length=min_length,
            do_sample=False,
        )[0]["summary_text"]
        return SummarizationResponse(text=text, summary=summary)

    def answer_question(self, question: str, context: str) -> QAResponse:
        self._validate_input(question)
        self._validate_input(context)
        result = self.model_registry.get_qa_pipeline()(question=question, context=context)
        return QAResponse(
            question=question,
            answer=result["answer"],
            score=float(result["score"]),
        )

    def chat(self, prompt: str, max_new_tokens: int, temperature: float) -> ChatResponse:
        self._validate_input(prompt)
        chatbot = self.model_registry.get_chatbot_pipeline()
        result = chatbot(
            prompt,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            do_sample=True,
            top_p=0.95,
            pad_token_id=chatbot.tokenizer.eos_token_id,
            num_return_sequences=1,
        )[0]["generated_text"]
        response_text = result[len(prompt) :].strip() or result
        return ChatResponse(prompt=prompt, response=response_text, model_type="gpt")

    def _validate_input(self, text: str) -> None:
        if len(text) > self.settings.max_input_chars:
            raise HTTPException(
                status_code=400,
                detail=f"Input too long. Maximum size is {self.settings.max_input_chars} characters.",
            )


@lru_cache
def get_analyzer() -> NLPAnalyzer:
    return NLPAnalyzer(get_settings(), get_model_registry())
