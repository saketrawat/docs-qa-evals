"""Docs Q&A: BM25 retrieval, with optional local answers through Ollama."""
import json, math, os, re, sys, urllib.request
from collections import Counter
from pathlib import Path

DOCS = Path(__file__).parent / "docs"
MODEL = os.getenv("OLLAMA_MODEL", "llama3.2")
STOP = set("a an and are can do does how i in is it of on or the to what when which with".split())

def tokenize(text):
    return [w for w in re.findall(r"[a-z0-9_]+", text.lower()) if w not in STOP]

def load_chunks(size=80, overlap=20):
    chunks = []
    for path in sorted(DOCS.glob("*.md")):
        words = path.read_text(encoding="utf-8").split()
        for start in range(0, len(words), size - overlap):
            text = " ".join(words[start:start + size])
            chunks.append({"source": path.name, "text": text, "tokens": tokenize(text)})
            if start + size >= len(words):
                break
    return chunks

def search(question, chunks, k=3, k1=1.5, b=0.75):
    if not chunks:
        return []
    avg = sum(len(c["tokens"]) for c in chunks) / len(chunks)
    df = Counter(t for c in chunks for t in set(c["tokens"]))
    scored = []
    for c in chunks:
        tf, score = Counter(c["tokens"]), 0.0
        for t in set(tokenize(question)):
            if tf[t]:
                idf = math.log(1 + (len(chunks) - df[t] + 0.5) / (df[t] + 0.5))
                score += idf * tf[t] * (k1 + 1) / (tf[t] + k1 * (1 - b + b * len(c["tokens"]) / avg))
        if score > 0:
            scored.append((score, c))
    scored.sort(key=lambda x: x[0], reverse=True)
    return [c for _, c in scored[:k]]

def answer(question, hits):
    context = "\n\n".join(f"[{h['source']}] {h['text']}" for h in hits)
    prompt = ("Answer only from the context and cite the file name in brackets. "
              "If the answer is not there, say you don't know.\n\n"
              f"Context:\n{context}\n\nQuestion: {question}")
    body = json.dumps({"model": MODEL, "prompt": prompt, "stream": False}).encode()
    req = urllib.request.Request("http://localhost:11434/api/generate", body,
                                 {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as res:
        return json.load(res)["response"]

if __name__ == "__main__":
    question = " ".join(sys.argv[1:]) or "How do I create a virtual environment?"
    hits = search(question, load_chunks())
    if not hits:
        sys.exit("No matching passages found.")
    try:
        print(answer(question, hits))
    except OSError as err:
        print(f"Could not get an answer from Ollama ({err}). Closest passages:\n")
        for h in hits:
            print(f"[{h['source']}] {h['text']}\n")
