"""Measures whether the right document is retrieved (hit rate and MRR)."""
import json
from pathlib import Path
from rag import load_chunks, search

chunks = load_chunks()
lines = (Path(__file__).parent / "questions.jsonl").read_text(encoding="utf-8").splitlines()
cases = [json.loads(line) for line in lines if line.strip()]
hit1 = hit3 = mrr = 0
for case in cases:
    sources = [h["source"] for h in search(case["question"], chunks)]
    if case["source"] in sources:
        rank = sources.index(case["source"]) + 1
        hit1 += rank == 1
        hit3 += 1
        mrr += 1 / rank
    else:
        print("MISS:", case["question"])
n = len(cases)
print(f"Questions: {n}  Hit@1: {hit1/n:.2f}  Hit@3: {hit3/n:.2f}  MRR: {mrr/n:.2f}")
