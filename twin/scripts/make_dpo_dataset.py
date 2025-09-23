import os, json, argparse, random

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sft_file", required=True)
    ap.add_argument("--out", default="twin/data/dpo.jsonl")
    ap.add_argument("--n", type=int, default=40)
    args = ap.parse_args()

    rows = [json.loads(l) for l in open(args.sft_file, encoding="utf-8") if l.strip()]
    with open(args.out, "w", encoding="utf-8") as out:
        for r in random.sample(rows, min(args.n, len(rows))):
            out.write(json.dumps({"prompt": r["prompt"], "chosen": r["response"], "rejected": r["response"][:20]+"..."}, ensure_ascii=False)+"\n")
    print("DPO dataset written to", args.out)

if __name__ == "__main__":
    main()
