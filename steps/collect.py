from zenml import step
from typing import List, Dict
import os, pathlib
from pypdf import PdfReader

def _read_text_file(path: str) -> str:
    with open(path, 'r', encoding='utf-8', errors='ignore') as f:
        return f.read()

def _read_pdf(path: str) -> str:
    try:
        reader = PdfReader(path)
        pages = [p.extract_text() or "" for p in reader.pages]
        return "\n".join(pages)
    except Exception as e:
        return ""

@step(enable_cache=False)
def collect_step(input_dir: str) -> List[Dict]:
    records: List[Dict] = []
    for root, _, files in os.walk(input_dir):
        for name in files:
            path = os.path.join(root, name)
            ext = pathlib.Path(name).suffix.lower()
            text = ""
            if ext in (".txt", ".md"):
                text = _read_text_file(path)
            elif ext in (".pdf",):
                text = _read_pdf(path)
            else:
                continue
            if text.strip():
                records.append({"path": path, "text": text})
    return records
