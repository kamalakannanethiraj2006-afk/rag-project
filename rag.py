#!/usr/bin/env python3
"""Minimal retrieval-augmented answering over your own documents.

Pipeline: load .txt/.md files -> chunk -> embed (TF-IDF vectors) -> retrieve top-k
by cosine similarity -> answer ONLY from retrieved passages, citing the source.
If nothing is similar enough, say the answer is not in the documents.

Usage:
    python rag.py "How long do solar panels last?"
    python rag.py                      # interactive mode
    python rag.py -d my_docs -k 3 -t 0.15 "question"
"""
import argparse, math, re, sys
from collections import Counter
from pathlib import Path

STOPWORDS = set("""a an the is are was were be been of in on at to for from by with and or as it its this that
these those what which who whom how when where why do does did can could should would will about into than then
there their they them he she his her you your we our i me my not no so if but also just over under per each""".split())


def tokenize(text):
    words = [w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in STOPWORDS]
    # very light stemming so "lasts"/"last", "panels"/"panel" match
    return [w[:-1] if len(w) > 3 and w.endswith("s") and not w.endswith("ss") else w for w in words]


def load_documents(folder):
    docs = []
    for p in sorted(Path(folder).glob("**/*")):
        if p.suffix.lower() in {".txt", ".md"}:
            docs.append((p.name, p.read_text(encoding="utf-8", errors="ignore")))
    return docs


def chunk_text(text, size=60, overlap=15):
    """Split into overlapping windows of `size` words."""
    words = text.split()
    step = max(1, size - overlap)
    chunks = []
    for i in range(0, max(len(words), 1), step):
        piece = " ".join(words[i:i + size])
        if piece:
            chunks.append(piece)
        if i + size >= len(words):
            break
    return chunks


class Index:
    def __init__(self, docs, size=60, overlap=15):
        self.chunks = []  # (source, chunk_id, text)
        for name, text in docs:
            for n, c in enumerate(chunk_text(text, size, overlap), 1):
                self.chunks.append((name, n, c))
        toks = [tokenize(c[2]) for c in self.chunks]
        df = Counter(t for ts in toks for t in set(ts))
        N = len(self.chunks)
        self.idf = {t: math.log((1 + N) / (1 + d)) + 1 for t, d in df.items()}
        self.vecs = [self.embed_tokens(ts) for ts in toks]

    def embed_tokens(self, tokens):
        tf = Counter(t for t in tokens if t in self.idf)
        vec = {t: c * self.idf[t] for t, c in tf.items()}
        norm = math.sqrt(sum(v * v for v in vec.values())) or 1.0
        return {t: v / norm for t, v in vec.items()}

    def embed(self, text):
        return self.embed_tokens(tokenize(text))

    def search(self, query, k=3):
        q = self.embed(query)
        scored = []
        for (src, n, text), v in zip(self.chunks, self.vecs):
            score = sum(w * v.get(t, 0.0) for t, w in q.items())
            scored.append((score, src, n, text))
        scored.sort(reverse=True)
        return scored[:k]


def best_sentences(query, text, n=2):
    q = set(tokenize(query))
    sents = re.split(r"(?<=[.!?])\s+", text)
    scores = [len(q & set(tokenize(s))) for s in sents]
    best = max(scores, default=0)
    if best == 0:
        return []
    return [s for s, sc in zip(sents, scores) if sc == best][:n]


def answer(index, question, k=3, threshold=0.15):
    hits = [h for h in index.search(question, k) if h[0] >= threshold]
    if not hits:
        return ("I couldn't find that in the documents, so I won't guess.", [])
    top = hits[0]
    sents = best_sentences(question, top[3])
    text = " ".join(sents) if sents else top[3]
    return (f"{text}  [source: {top[1]}, chunk {top[2]}]", hits)


def show(index, question, k, threshold):
    ans, hits = answer(index, question, k, threshold)
    print(f"\nQ: {question}\nA: {ans}")
    if hits:
        print("\nRetrieved passages:")
        for score, src, n, text in hits:
            print(f"  - ({src}, chunk {n}, score {score:.2f}) {text}")
    print()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("question", nargs="?")
    ap.add_argument("-d", "--docs", default="docs")
    ap.add_argument("-k", type=int, default=3, help="passages to retrieve")
    ap.add_argument("-t", "--threshold", type=float, default=0.15, help="min similarity to count as found")
    a = ap.parse_args()
    docs = load_documents(a.docs)
    if not docs:
        sys.exit(f"No .txt/.md files found in '{a.docs}'.")
    index = Index(docs)
    print(f"Indexed {len(docs)} documents into {len(index.chunks)} chunks.")
    if a.question:
        show(index, a.question, a.k, a.threshold)
    else:
        while True:
            try:
                q = input("Ask (blank to quit): ").strip()
            except EOFError:
                break
            if not q:
                break
            show(index, q, a.k, a.threshold)


if __name__ == "__main__":
    main()
