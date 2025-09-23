import os, json, argparse, random
from dotenv import load_dotenv
try:
    from openai import OpenAI
except ImportError:
    OpenAI = None

load_dotenv()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw_dir", required=True)
    ap.add_argument("--out", default="twin/data/sft.jsonl")
    ap.add_argument("--n", type=int, default=60)
    args = ap.parse_args()

    os.makedirs(os.path.dirname(args.out), exist_ok=True)

    client = None
    if OpenAI and os.getenv("OPENAI_API_KEY"):
        client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

    with open(args.out, "w", encoding="utf-8") as out:
        if client:
            prompt = "Generate JSON lines with {prompt, response} pairs in this writing style."
            resp = client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[{"role": "user", "content": prompt}],
                temperature=0.8,
            )
            text = resp.choices[0].message.content
            for line in text.splitlines():
                try:
                    obj = json.loads(line)
                    if "prompt" in obj and "response" in obj:
                        out.write(json.dumps(obj, ensure_ascii=False) + "\n")
                except:
                    continue
        else:
            # fallback dummy dataset
            seeds = [
                ("Summarize:", "Summary here."),
                ("Make a checklist:", "- [ ] item 1\n- [ ] item 2"),
            ]
            for _ in range(args.n):
                p, r = random.choice(seeds)
                out.write(json.dumps({"prompt": p, "response": r}, ensure_ascii=False) + "\n")

    print(f"Wrote SFT dataset to {args.out}")

if __name__ == "__main__":
    main()