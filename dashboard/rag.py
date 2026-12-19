import faiss
import pandas as pd
from sentence_transformers import SentenceTransformer

KB_DIR = "verified_kb_index"
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

PROMPT = """You are helping family caregivers of people with dementia.
Answer the question using ONLY the numbered sources below.
- Cite sources in square brackets, for example [1] or [2][3], after the sentence they support.
- If the sources do not contain the answer, say that the verified sources do not cover this question. Do not use outside knowledge.
- Keep the answer under 150 words, in plain language.
- Do not give medication doses. Suggest speaking to a doctor for medical decisions.

Sources:
{sources}

Question: {question}"""


def load_kb():
    index = faiss.read_index(f"{KB_DIR}/kb.index")
    chunks = pd.read_csv(f"{KB_DIR}/chunks.csv", encoding="utf-8-sig").fillna("")
    model = SentenceTransformer(MODEL_NAME)
    return index, chunks, model


def search(query, index, chunks, model, k=5, max_per_file=2):
    q = model.encode([query], normalize_embeddings=True)
    scores, ids = index.search(q, 50)

    results, per_file = [], {}
    for score, i in zip(scores[0], ids[0]):
        row = chunks.iloc[i]
        f = row["file"]
        if per_file.get(f, 0) >= max_per_file:
            continue
        per_file[f] = per_file.get(f, 0) + 1
        results.append({**row.to_dict(), "score": float(score)})
        if len(results) == k:
            break
    return results


def answer(question, index, chunks, model, client, min_score=0.40):
    hits = search(question, index, chunks, model)
    if not hits or hits[0]["score"] < min_score:
        return "The verified sources do not cover this question closely enough to answer it.", []

    sources = "\n\n".join(
        f"[{n}] {h['organisation']} ({h['year']}). {h['title']}.\n{h['chunk']}"
        for n, h in enumerate(hits, 1)
    )
    response = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=PROMPT.format(sources=sources, question=question),
    )
    return response.text, hits