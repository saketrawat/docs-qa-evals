# Docs Q&A with Evals

Ask questions about a set of documents, get cited answers, and measure how good retrieval is.

## Run it
Needs Python 3.9 or later. No packages to install.

    python rag.py "How do I create a virtual environment?"
    python evaluate.py

For written answers, install Ollama (free, runs on your computer), then run `ollama pull llama3.2`.
Without it, `rag.py` prints the closest passages.

## Results
| Version | Questions | Hit@1 | Hit@3 | MRR |
|---|---|---|---|---|
| BM25 baseline | | | | |

The included documents and questions are tiny samples to prove the code runs. Their scores mean little.

## Next steps
- [ ] Replace the samples with 50-100 pages of public documentation (check its licence)
- [ ] Write 30 test questions and record the baseline
- [ ] Try other chunk sizes
- [ ] Add embeddings and hybrid search
- [ ] Add reranking
- [ ] Evaluate answer correctness and citations, not only retrieval
