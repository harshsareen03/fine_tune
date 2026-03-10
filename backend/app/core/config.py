from functools import lru_cache

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    project_name: str = "AI NLP Analyzer"
    version: str = "1.0.0"
    api_prefix: str = "/api"
    api_host: str = "0.0.0.0"
    api_port: int = 8000
    api_base_url: str = "http://localhost:8000"
    sentiment_model_name: str = Field(
        default="textattack/bert-base-uncased-SST-2", alias="SENTIMENT_MODEL_NAME"
    )
    ner_model_name: str = Field(
        default="Jean-Baptiste/roberta-large-ner-english", alias="NER_MODEL_NAME"
    )
    summarization_model_name: str = Field(default="t5-small", alias="SUMMARIZATION_MODEL_NAME")
    qa_model_name: str = Field(
        default="deepset/bert-base-cased-squad2", alias="QA_MODEL_NAME"
    )
    chatbot_model_name: str = Field(default="distilgpt2", alias="CHATBOT_MODEL_NAME")
    max_input_chars: int = Field(default=5000, alias="MAX_INPUT_CHARS")

    model_config = SettingsConfigDict(env_file=".env", case_sensitive=False, extra="ignore")


@lru_cache
def get_settings() -> Settings:
    return Settings()

