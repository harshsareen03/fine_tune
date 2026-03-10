# AI NLP Analyzer using Transformers

A production-oriented repository for serving and exploring core NLP tasks with Hugging Face Transformers. The project combines a FastAPI backend, a Streamlit frontend, reusable model services, evaluation utilities, and a LoRA fine-tuning example.

## Features

- Sentiment analysis with a BERT classifier
- Named entity recognition with a RoBERTa token classification model
- Abstractive summarization with T5
- Extractive question answering with BERT
- GPT-style chatbot generation
- LoRA fine-tuning example with PEFT
- Task-specific evaluation helpers
- Dockerized local deployment

## Project Structure

```text
.
├── backend/
│   └── app/
│       ├── api/routes/
│       ├── core/
│       ├── models/
│       └── services/
├── frontend/
├── training/
├── Dockerfile
├── docker-compose.yml
├── README.md
└── requirements.txt
```

## Models

Default models are configurable through environment variables:

- Sentiment: `textattack/bert-base-uncased-SST-2`
- NER: `Jean-Baptiste/roberta-large-ner-english`
- Summarization: `t5-small`
- QA: `deepset/bert-base-cased-squad2`
- Chatbot: `distilgpt2`

## Local Setup

1. Create and activate a virtual environment.
2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Start the API:

```bash
uvicorn backend.app.main:app --reload
```

4. In another terminal, start Streamlit:

```bash
streamlit run frontend/streamlit_app.py
```

5. Open:

- API docs: `http://localhost:8000/docs`
- Frontend: `http://localhost:8501`

## Docker Deployment

Build and run both services:

```bash
docker compose up --build
```

Service endpoints:

- API: `http://localhost:8000`
- Streamlit: `http://localhost:8501`

## Environment Variables

```bash
API_HOST=0.0.0.0
API_PORT=8000
API_BASE_URL=http://localhost:8000
SENTIMENT_MODEL_NAME=textattack/bert-base-uncased-SST-2
NER_MODEL_NAME=Jean-Baptiste/roberta-large-ner-english
SUMMARIZATION_MODEL_NAME=t5-small
QA_MODEL_NAME=deepset/bert-base-cased-squad2
CHATBOT_MODEL_NAME=distilgpt2
MAX_INPUT_CHARS=5000
```

## API Endpoints

- `GET /health`
- `POST /api/v1/analyze/sentiment`
- `POST /api/v1/analyze/ner`
- `POST /api/v1/analyze/summarize`
- `POST /api/v1/analyze/question-answer`
- `POST /api/v1/analyze/chat`
- `GET /api/v1/models`

## LoRA Fine-Tuning Example

The example script uses the `ag_news` dataset and applies LoRA adapters to a sequence classification backbone.

```bash
python training/lora_finetune.py
```

Adjust batch size, rank, alpha, and target modules inside the script or extend it for CLI arguments if you need experiment automation.

## Evaluation Utilities

Run the example evaluation helpers:

```bash
python training/evaluate.py
```

The module includes metrics for:

- Classification: accuracy, precision, recall, F1
- NER: seqeval precision, recall, F1
- Summarization: ROUGE
- QA: exact match and token-level F1

## Notes



1st terminal --end points

python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
uvicorn backend.app.main:app --reload
In a second terminal:


2nd terminal--frontend
source .venv/bin/activate
streamlit run frontend/streamlit_app.py
Then open:

API docs: http://localhost:8000/docs
Frontend: http://localhost:8501

