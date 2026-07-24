"""
RAG (Retrieval-Augmented Generation) layer over brand guidelines and KPI
knowledge-base documents -- "Build RAG pipelines... to enable contextual
knowledge retrieval and AI-driven narrative insights across structured and
unstructured marketing data" from the JD.

Same explainability-first choice as the rest of this project: retrieval is
TF-IDF + cosine similarity (auditable -- you can see exactly which
document chunk grounded an answer) rather than an opaque dense-embedding
index. Same honest-fallback pattern as the other modules: if no
ANTHROPIC_API_KEY is set, returns the retrieved chunk(s) directly with a
deterministic template instead of calling an LLM.
"""
import glob
import os
import re

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

KB_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "knowledge_base")


def load_and_chunk_documents(kb_dir=None):
    """Splits each markdown doc into chunks on '## ' headers."""
    kb_dir = kb_dir or KB_DIR
    chunks = []
    for path in sorted(glob.glob(os.path.join(kb_dir, "*.md"))):
        with open(path, "r", encoding="utf-8") as f:
            text = f.read()
        doc_name = os.path.basename(path)
        sections = re.split(r"\n(?=## )", text)
        for section in sections:
            section = section.strip()
            if not section or section.startswith("# "):
                # keep title-only preamble merged into the first real section
                continue
            title_match = re.match(r"##\s*(.+)", section)
            title = title_match.group(1).strip() if title_match else doc_name
            chunks.append({"doc": doc_name, "title": title, "text": section})
    return chunks


class KnowledgeRetriever:
    def __init__(self, chunks=None):
        self.chunks = chunks or load_and_chunk_documents()
        self.vectorizer = TfidfVectorizer(stop_words="english")
        corpus = [c["text"] for c in self.chunks]
        self.matrix = self.vectorizer.fit_transform(corpus) if corpus else None

    def retrieve(self, query, top_k=2):
        if not self.chunks:
            return []
        query_vec = self.vectorizer.transform([query])
        sims = cosine_similarity(query_vec, self.matrix).flatten()
        ranked_idx = sims.argsort()[::-1][:top_k]
        return [
            {**self.chunks[i], "similarity": float(sims[i])}
            for i in ranked_idx if sims[i] > 0
        ]


def _fallback_answer(query, retrieved):
    if not retrieved:
        return "No relevant guidance found in the knowledge base for this question."
    lines = [f"Based on '{r['doc']}' -> \"{r['title']}\":\n{r['text']}" for r in retrieved]
    return "\n\n---\n\n".join(lines)


def answer_question(query, retriever=None, top_k=2):
    """Retrieves relevant chunks, then (if configured) asks an LLM to
    synthesize a grounded answer using ONLY that retrieved context --
    the same scoped-LLM discipline used in the re-ranker/recommendation
    modules elsewhere in this project."""
    retriever = retriever or KnowledgeRetriever()
    retrieved = retriever.retrieve(query, top_k=top_k)

    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key or not retrieved:
        return {
            "query": query,
            "answer": _fallback_answer(query, retrieved),
            "sources": [{"doc": r["doc"], "title": r["title"]} for r in retrieved],
            "mode": "fallback",
        }

    try:
        import anthropic
        context = "\n\n".join(f"[{r['doc']} -- {r['title']}]\n{r['text']}" for r in retrieved)
        prompt = (
            "Answer the question using ONLY the context below. Do not use outside "
            "knowledge or invent facts not present in the context. If the context "
            "doesn't answer the question, say so explicitly.\n\n"
            f"CONTEXT:\n{context}\n\nQUESTION: {query}"
        )
        client = anthropic.Anthropic(api_key=api_key)
        resp = client.messages.create(
            model="claude-haiku-4-5",
            max_tokens=300,
            messages=[{"role": "user", "content": prompt}],
        )
        answer = resp.content[0].text
        mode = "llm"
    except Exception:
        answer = _fallback_answer(query, retrieved)
        mode = "fallback"

    return {
        "query": query,
        "answer": answer,
        "sources": [{"doc": r["doc"], "title": r["title"]} for r in retrieved],
        "mode": mode,
    }
