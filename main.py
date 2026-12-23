import torch
import numpy as np
import evaluate
from datasets import load_dataset, DatasetDict
from transformers import (
    AutoTokenizer,
    AutoModelForSeq2SeqLM,
    DataCollatorForSeq2Seq,
    Seq2SeqTrainingArguments,
    Seq2SeqTrainer,
)

model_name = "Helsinki-NLP/opus-mt-en-fr"
max_len = 128

def main():
    raw = load_dataset("Helsinki-NLP/opus_books", "en-fr")["train"]
    split1 = raw.train_test_split(test_size=0.2, seed=42)
    split2 = split1["test"].train_test_split(test_size=0.5, seed=42)
    dataset = DatasetDict({"train": split1["train"], "validation": split2["train"], "test": split2["test"]})


    dataset["train"] = dataset["train"].select(range(20000))
    dataset["validation"] = dataset["validation"].select(range(1000))
    dataset["test"] = dataset["test"].select(range(1000))
    print(dataset)

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_name)

    def preprocess_function(examples):
        inputs = [t["en"] for t in examples["translation"]]
        targets = [t["fr"] for t in examples["translation"]]
        return tokenizer(inputs, text_target = targets, max_length=max_len, truncation=True)
    tokenized_datasets = dataset.map(preprocess_function, batched=True, remove_columns=dataset["train"].column_names)


    data_collator = DataCollatorForSeq2Seq(tokenizer, model=model)
    args = Seq2SeqTrainingArguments(
        output_dir="mt_en_fr",
        eval_strategy="epoch",
        save_strategy="epoch",
        learning_rate=2e-5,
        per_device_train_batch_size=16,
        per_device_eval_batch_size=32,
        weight_decay=0.01,
        save_total_limit=2,
        num_train_epochs=3,
        predict_with_generate=True,
        fp16=True,
        logging_steps=100,
    )

    metric = evaluate.load("sacrebleu")
    def compute_metrics(eval_preds):
        preds, labels = eval_preds
        if isinstance(preds, tuple):
            preds = preds[0]
        preds = np.where(preds != -100, preds, tokenizer.pad_token_id)
        decoded_preds = tokenizer.batch_decode(preds, skip_special_tokens=True)
        labels = np.where(labels != -100, labels, tokenizer.pad_token_id)
        decoded_labels = tokenizer.batch_decode(labels, skip_special_tokens=True)
        result = metric.compute(predictions=decoded_preds, references=[[l] for l in decoded_labels])
        return {"bleu": result["score"]}

    trainer = Seq2SeqTrainer(
        model=model, 
        args=args,
        train_dataset=tokenized_datasets["train"],
        eval_dataset=tokenized_datasets["validation"],
        processing_class=tokenizer,
        data_collator=data_collator,
        compute_metrics=compute_metrics,
    )


    trainer.train()
    print(trainer.evaluate())   
    print(trainer.evaluate(tokenized_datasets["test"], metric_key_prefix="test"))
    trainer.save_model("mt_en_fr-final")
    tokenizer.save_pretrained("mt_en_fr-final")

if __name__ == "__main__":
    main()