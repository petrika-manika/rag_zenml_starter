from zenml import step
from typing import List, Dict
import re

@step
def clean_step(docs: List[Dict]) -> List[Dict]:
    cleaned = []
    for d in docs:
        t = d["text"]
        t = t.replace("\r\n", "\n").replace("\r", "\n")
        t = re.sub(r"[\t\f\v]+", " ", t)
        t = re.sub(r"\s+", " ", t).strip()
        cleaned.append({"path": d["path"], "text": t})
    return cleaned
