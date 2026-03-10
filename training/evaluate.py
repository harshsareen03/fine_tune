from __future__ import annotations

from collections import Counter

from rouge_score import rouge_scorer
from seqeval.metrics import f1_score as ner_f1_score
from seqeval.metrics import precision_score as ner_precision_score
from seqeval.metrics import recall_score as ner_recall_score
from sklearn.metrics import accuracy_score, precision_recall_fscore_support


def classification_metrics(predictions: list[int], labels: list[int]) -> dict[str, float]:
    precision, recall, f1, _ = precision_recall_fscore_support(
        labels, predictions, average="weighted", zero_division=0
    )
    return {
        "accuracy": accuracy_score(labels, predictions),
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


def ner_metrics(predictions: list[list[str]], labels: list[list[str]]) -> dict[str, float]:
    return {
        "precision": ner_precision_score(labels, predictions),
        "recall": ner_recall_score(labels, predictions),
        "f1": ner_f1_score(labels, predictions),
    }


def summarization_metrics(predictions: list[str], references: list[str]) -> dict[str, float]:
    scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)
    scores = Counter()
    for prediction, reference in zip(predictions, references, strict=True):
        result = scorer.score(reference, prediction)
        for key, value in result.items():
            scores[key] += value.fmeasure
    total = max(len(predictions), 1)
    return {metric: value / total for metric, value in scores.items()}


def qa_metrics(predictions: list[str], references: list[str]) -> dict[str, float]:
    exact_matches = []
    f1_scores = []
    for prediction, reference in zip(predictions, references, strict=True):
        exact_matches.append(int(normalize_text(prediction) == normalize_text(reference)))
        f1_scores.append(token_f1(prediction, reference))
    total = max(len(predictions), 1)
    return {
        "exact_match": sum(exact_matches) / total,
        "f1": sum(f1_scores) / total,
    }


def normalize_text(text: str) -> str:
    return " ".join(text.lower().strip().split())


def token_f1(prediction: str, reference: str) -> float:
    pred_tokens = normalize_text(prediction).split()
    ref_tokens = normalize_text(reference).split()
    common = Counter(pred_tokens) & Counter(ref_tokens)
    overlap = sum(common.values())
    if not pred_tokens or not ref_tokens:
        return float(pred_tokens == ref_tokens)
    if overlap == 0:
        return 0.0
    precision = overlap / len(pred_tokens)
    recall = overlap / len(ref_tokens)
    return 2 * precision * recall / (precision + recall)


if __name__ == "__main__":
    print(
        {
            "classification": classification_metrics([1, 0, 1], [1, 0, 0]),
            "ner": ner_metrics(
                [["B-PER", "O", "B-LOC"]],
                [["B-PER", "O", "B-LOC"]],
            ),
            "summarization": summarization_metrics(
                ["Transformers enable flexible NLP systems."],
                ["Transformers enable adaptable NLP systems."],
            ),
            "qa": qa_metrics(["self-attention"], ["self-attention"]),
        }
    )

