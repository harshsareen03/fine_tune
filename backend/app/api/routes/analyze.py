from fastapi import APIRouter, Depends

from backend.app.models.schemas import (
    ChatRequest,
    ChatResponse,
    ModelsResponse,
    NERRequest,
    NERResponse,
    QARequest,
    QAResponse,
    SentimentRequest,
    SentimentResponse,
    SummarizationRequest,
    SummarizationResponse,
)
from backend.app.services.analyzer import NLPAnalyzer, get_analyzer


router = APIRouter(prefix="/v1", tags=["analysis"])


@router.get("/models", response_model=ModelsResponse)
async def list_models(analyzer: NLPAnalyzer = Depends(get_analyzer)) -> ModelsResponse:
    return ModelsResponse(models=analyzer.model_registry.list_models())


@router.post("/analyze/sentiment", response_model=SentimentResponse)
async def analyze_sentiment(
    request: SentimentRequest, analyzer: NLPAnalyzer = Depends(get_analyzer)
) -> SentimentResponse:
    return analyzer.sentiment(request.text)


@router.post("/analyze/ner", response_model=NERResponse)
async def analyze_ner(
    request: NERRequest, analyzer: NLPAnalyzer = Depends(get_analyzer)
) -> NERResponse:
    return analyzer.ner(request.text)


@router.post("/analyze/summarize", response_model=SummarizationResponse)
async def summarize_text(
    request: SummarizationRequest, analyzer: NLPAnalyzer = Depends(get_analyzer)
) -> SummarizationResponse:
    return analyzer.summarize(
        request.text,
        max_length=request.max_length,
        min_length=request.min_length,
    )


@router.post("/analyze/question-answer", response_model=QAResponse)
async def answer_question(
    request: QARequest, analyzer: NLPAnalyzer = Depends(get_analyzer)
) -> QAResponse:
    return analyzer.answer_question(request.question, request.context)


@router.post("/analyze/chat", response_model=ChatResponse)
async def chat(request: ChatRequest, analyzer: NLPAnalyzer = Depends(get_analyzer)) -> ChatResponse:
    return analyzer.chat(
        prompt=request.prompt,
        max_new_tokens=request.max_new_tokens,
        temperature=request.temperature,
    )

