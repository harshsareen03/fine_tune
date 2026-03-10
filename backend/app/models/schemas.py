from typing import Literal

from pydantic import BaseModel, Field, field_validator


class TextRequest(BaseModel):
    text: str = Field(..., min_length=1, description="Input text to analyze.")


class SentimentRequest(TextRequest):
    pass


class SentimentResult(BaseModel):
    label: str
    score: float


class SentimentResponse(BaseModel):
    text: str
    result: SentimentResult


class NERRequest(TextRequest):
    pass


class Entity(BaseModel):
    word: str
    entity_group: str
    score: float
    start: int
    end: int


class NERResponse(BaseModel):
    text: str
    entities: list[Entity]


class SummarizationRequest(TextRequest):
    min_length: int = Field(default=30, ge=5, le=512)
    max_length: int = Field(default=120, ge=10, le=1024)

    @field_validator("max_length")
    @classmethod
    def validate_lengths(cls, value: int, info) -> int:
        min_length = info.data.get("min_length", 30)
        if value <= min_length:
            raise ValueError("max_length must be greater than min_length")
        return value


class SummarizationResponse(BaseModel):
    text: str
    summary: str


class QARequest(BaseModel):
    question: str = Field(..., min_length=1)
    context: str = Field(..., min_length=1)


class QAResponse(BaseModel):
    question: str
    answer: str
    score: float


class ChatRequest(BaseModel):
    prompt: str = Field(..., min_length=1)
    max_new_tokens: int = Field(default=80, ge=8, le=512)
    temperature: float = Field(default=0.7, ge=0.1, le=2.0)


class ChatResponse(BaseModel):
    prompt: str
    response: str
    model_type: Literal["gpt"]


class ModelsResponse(BaseModel):
    models: dict[str, str]

