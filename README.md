# Retrieval-Augmented Answers (Task 03)

Answers questions from **your own documents** instead of a model's memory, and cites where each answer came from.

## How it works
1. **Chunk and embed** – every `.txt`/`.md` file in `docs/` is split into overlapping 60-word chunks. Each chunk is embedded as a TF-IDF vector (pure Python, no dependencies).
2. **Retrieve** – the question is embedded the same way and compared to all chunks by cosine similarity; the top-k are kept.
3. **Answer with sources** – the answer is built only from the best-matching sentences, tagged `[source: file, chunk n]`, and the retrieved passages are printed below it with their scores.
4. **Honest "not in the documents"** – if no chunk scores above the threshold (default 0.15), it replies that it couldn't find the answer instead of guessing.

## Run
Requires Python 3.8+ only.

    python rag.py "How long do solar panels last?"
    python rag.py                      # interactive mode
    python rag.py -d my_docs -k 3 -t 0.15 "your question"

Put your own `.txt`/`.md` files in `docs/` (two samples are included).

## Decisions
- **TF-IDF instead of a neural embedding model**: keeps it runnable anywhere with no API key or install. The `Index.embed` method is the single place to swap in `sentence-transformers` or an API embedding.
- **Extractive answers** (no LLM): guarantees the answer is grounded in the documents. An LLM could be added to rephrase the retrieved passages.
- **Threshold 0.15**: tuned on the sample docs; raise it for stricter "not found" behaviour, lower it for more lenient matching.

## Example
    Q: What is the capital of Australia?
    A: I couldn't find that in the documents, so I won't guess.
