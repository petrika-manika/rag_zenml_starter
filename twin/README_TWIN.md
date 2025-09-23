# LLM Twin Add-On (SFT + DPO, LoRA/QLoRA, Comet ML)

## Steps
1. **Generate instruction dataset** (using GPT-4o-mini + your style docs):
   ```bash
   python twin/scripts/make_sft_dataset.py --raw_dir ./data/raw --out twin/data/sft.jsonl --n 60
