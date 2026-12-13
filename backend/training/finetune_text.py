"""Fine-tune BERT for multi-class emotion classification (dair-ai/emotion, Twitter data).

python -m training.finetune_text --model bert-base-uncased --epochs 3 --push-to-s3
"""

import argparse

import numpy as np
from datasets import load_dataset
from sklearn.metrics import accuracy_score, f1_score
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="bert-base-uncased")
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--out", default="artifacts/text-model")
    args = p.parse_args()

    ds = load_dataset("dair-ai/emotion")
    labels = ds["train"].features["label"].names
    tok = AutoTokenizer.from_pretrained(args.model)
    ds = ds.map(lambda b: tok(b["text"], truncation=True), batched=True)

    model = AutoModelForSequenceClassification.from_pretrained(
        args.model,
        num_labels=len(labels),
        id2label=dict(enumerate(labels)),
        label2id={name: i for i, name in enumerate(labels)},
    )

    def metrics(pred):
        y = np.argmax(pred.predictions, axis=-1)
        return {"accuracy": accuracy_score(pred.label_ids, y), "f1": f1_score(pred.label_ids, y, average="weighted")}

    trainer = Trainer(
        model=model,
        args=TrainingArguments(
            args.out,
            num_train_epochs=args.epochs,
            per_device_train_batch_size=32,
            eval_strategy="epoch",
            save_strategy="epoch",
            load_best_model_at_end=True,
            metric_for_best_model="f1",
            fp16=True,
            report_to="none",
        ),
        train_dataset=ds["train"],
        eval_dataset=ds["validation"],
        tokenizer=tok,
        data_collator=DataCollatorWithPadding(tok),
        compute_metrics=metrics,
    )
    trainer.train()
    print(trainer.evaluate(ds["test"]))
    trainer.save_model(args.out)


if __name__ == "__main__":
    main()
