import os, json, argparse
import torch
from datasets import Dataset
from transformers import AutoTokenizer, AutoModelForCausalLM, Trainer, TrainingArguments
from peft import LoraConfig, get_peft_model

def load_jsonl(path):
    rows = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
    return Dataset.from_list(rows).map(lambda x: {"text": f"### Instruction:\n{x['prompt']}\n\n### Response:\n{x['response']}"})

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base_model", default="TinyLlama/TinyLlama-1.1B-Chat-v1.0")
    ap.add_argument("--data_file", required=True)
    ap.add_argument("--output_dir", default="twin/checkpoints/sft-twin")
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--batch_size", type=int, default=2)
    args = ap.parse_args()

    ds = load_jsonl(args.data_file)
    tok = AutoTokenizer.from_pretrained(args.base_model)
    tok.pad_token = tok.eos_token

    model = AutoModelForCausalLM.from_pretrained(args.base_model)
    model = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, task_type="CAUSAL_LM"))

    def tokenize(batch): return tok(batch["text"], truncation=True, padding="max_length", max_length=512)
    tokenized = ds.map(tokenize, batched=True, remove_columns=ds.column_names)

    args_train = TrainingArguments(output_dir=args.output_dir, per_device_train_batch_size=args.batch_size, num_train_epochs=args.epochs)
    Trainer(model=model, args=args_train, train_dataset=tokenized, tokenizer=tok).train()
    model.save_pretrained(args.output_dir)
    tok.save_pretrained(args.output_dir)
    print("SFT done:", args.output_dir)

if __name__ == "__main__":
    main()
