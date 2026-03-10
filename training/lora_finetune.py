from __future__ import annotations

from dataclasses import dataclass

import evaluate
import numpy as np
from datasets import load_dataset
from peft import LoraConfig, TaskType, get_peft_model
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
)


@dataclass(frozen=True)
class FineTuneConfig:
    model_name: str = "distilbert-base-uncased"
    dataset_name: str = "ag_news"
    output_dir: str = "artifacts/lora-ag-news"
    max_length: int = 256
    rank: int = 8
    alpha: int = 16
    dropout: float = 0.1
    learning_rate: float = 2e-4
    train_batch_size: int = 8
    eval_batch_size: int = 8
    epochs: int = 1


def main() -> None:
    config = FineTuneConfig()
    dataset = load_dataset(config.dataset_name)
    tokenizer = AutoTokenizer.from_pretrained(config.model_name)

    def tokenize(batch):
        return tokenizer(
            batch["text"],
            truncation=True,
            max_length=config.max_length,
        )

    tokenized = dataset.map(tokenize, batched=True)
    tokenized = tokenized.rename_column("label", "labels")
    tokenized.set_format(type="torch", columns=["input_ids", "attention_mask", "labels"])

    base_model = AutoModelForSequenceClassification.from_pretrained(
        config.model_name,
        num_labels=4,
    )
    lora_config = LoraConfig(
        task_type=TaskType.SEQ_CLS,
        r=config.rank,
        lora_alpha=config.alpha,
        lora_dropout=config.dropout,
        target_modules=["q_lin", "v_lin"],
    )
    model = get_peft_model(base_model, lora_config)
    model.print_trainable_parameters()

    accuracy = evaluate.load("accuracy")
    f1_metric = evaluate.load("f1")

    def compute_metrics(eval_pred):
        logits, labels = eval_pred
        predictions = np.argmax(logits, axis=-1)
        return {
            "accuracy": accuracy.compute(predictions=predictions, references=labels)["accuracy"],
            "f1": f1_metric.compute(
                predictions=predictions,
                references=labels,
                average="weighted",
            )["f1"],
        }

    trainer = Trainer(
        model=model,
        args=TrainingArguments(
            output_dir=config.output_dir,
            learning_rate=config.learning_rate,
            per_device_train_batch_size=config.train_batch_size,
            per_device_eval_batch_size=config.eval_batch_size,
            num_train_epochs=config.epochs,
            evaluation_strategy="epoch",
            save_strategy="epoch",
            logging_steps=50,
            load_best_model_at_end=False,
            report_to="none",
        ),
        train_dataset=tokenized["train"].shuffle(seed=42).select(range(2000)),
        eval_dataset=tokenized["test"].shuffle(seed=42).select(range(500)),
        tokenizer=tokenizer,
        data_collator=DataCollatorWithPadding(tokenizer=tokenizer),
        compute_metrics=compute_metrics,
    )

    trainer.train()
    metrics = trainer.evaluate()
    trainer.save_model(config.output_dir)
    tokenizer.save_pretrained(config.output_dir)
    print(metrics)


if __name__ == "__main__":
    main()
