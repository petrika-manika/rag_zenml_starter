import os, json, argparse
import torch
from datasets import Dataset
from transformers import AutoTokenizer, AutoModelForCausalLM, TrainingArguments
from trl import DPOTrainer

def load_dpo(path):
    rows = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
    return Dataset.from_list(rows)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy_model", required=True)
    ap.add_argument("--ref_model", required=True)
    ap.add_argument("--data_file", required=True)
    ap.add_argument("--output_dir", default="twin/checkpoints/dpo-twin")
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--batch_size", type=int, default=2)
    args = ap.parse_args()

    ds = load_dpo(args.data_file)
    tok = AutoTokenizer.from_pretrained(args.policy_model)
    tok.pad_token = tok.eos_token

    policy = AutoModelForCausalLM.from_pretrained(args.policy_model)
    ref = AutoModelForCausalLM.from_pretrained(args.ref_model)

    training_args = TrainingArguments(output_dir=args.output_dir, per_device_train_batch_size=args.batch_size, num_train_epochs=args.epochs)
    trainer = DPOTrainer(model=policy, ref_model=ref, args=training_args, beta=0.1, train_dataset=ds, tokenizer=tok)
    trainer.train()
    trainer.model.save_pretrained(args.output_dir)
    tok.save_pretrained(args.output_dir)
    print("DPO done:", args.output_dir)

if __name__ == "__main__":
    main()
