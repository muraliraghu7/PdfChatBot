import streamlit as st
import pandas as pd
from pathlib import Path
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np
from transformers import pipeline

# -----------------------------
# 1. Load Excel file
# -----------------------------
@st.cache_data
def load_documents(file_path):
    df = pd.read_excel(file_path)
    documents = []
    for _, row in df.iterrows():
        documents.append({
            "title": row.get("title", ""),
            "section": row.get("section", ""),
            "source": str(file_path),
            "content": str(row.get("content", ""))
        })
    return documents

# -----------------------------
# 2. Chunking
# -----------------------------
def chunk_text(text, chunk_size=300):
    words = text.split()
    for i in range(0, len(words), chunk_size):
        yield " ".join(words[i:i+chunk_size])

def prepare_chunks(documents):
    chunks = []
    for doc in documents:
        for chunk in chunk_text(doc["content"]):
            chunks.append({
                "text": chunk,
                "metadata": {
                    "title": doc["title"],
                    "section": doc["section"],
                    "source": doc["source"]
                }
            })
    return chunks

# -----------------------------
# 3. Embeddings + FAISS
# -----------------------------
@st.cache_resource
def build_index(chunks):
    embed_model = SentenceTransformer("intfloat/e5-base-v2")
    texts = [c["text"] for c in chunks]
    embeddings = embed_model.encode(texts, convert_to_numpy=True)

    dimension = embeddings.shape[1]
    index = faiss.IndexFlatL2(dimension)
    index.add(embeddings)

    # BM25
    tokenized_corpus = [doc["text"].split() for doc in chunks]
    bm25 = BM25Okapi(tokenized_corpus)

    return embed_model, index, bm25, chunks

# -----------------------------
# 4. Hybrid Search
# -----------------------------
def hybrid_search(query, embed_model, index, bm25, chunks, top_k=5):
    bm25_scores = bm25.get_scores(query.split())

    query_emb = embed_model.encode([query], convert_to_numpy=True)
    D, I = index.search(query_emb, top_k)
    vector_scores = np.zeros(len(chunks))
    for rank, idx in enumerate(I[0]):
        vector_scores[idx] = 1 / (rank+1)

    combined_scores = bm25_scores + vector_scores
    top_indices = np.argsort(combined_scores)[::-1][:top_k]
    results = [chunks[i] for i in top_indices]
    return results

# -----------------------------
# 5. RAG Answer
# -----------------------------
@st.cache_resource
def load_llm():
    return pipeline("text-generation", model="google/flan-t5-base")

def rag_answer(query, embed_model, index, bm25, chunks, llm):
    retrieved = hybrid_search(query, embed_model, index, bm25, chunks, top_k=5)
    context = "\n".join([r["text"] for r in retrieved])
    prompt = f"Answer the question based on the context:\n\n{context}\n\nQuestion: {query}\nAnswer:"
    answer = llm(prompt, max_length=300, do_sample=False)[0]["generated_text"]
    sources = [r["metadata"] for r in retrieved]
    return answer, sources

# -----------------------------
# Streamlit UI
# -----------------------------
st.title("📚 RAG Demo with Hybrid Search")

uploaded_file = st.file_uploader("Upload an Excel file", type=["xlsx"])
if uploaded_file:
    documents = load_documents(uploaded_file)
    chunks = prepare_chunks(documents)
    embed_model, index, bm25, chunks = build_index(chunks)
    llm = load_llm()

    query = st.text_input("Enter your question:")
    if query:
        answer, sources = rag_answer(query, embed_model, index, bm25, chunks, llm)
        st.subheader("Answer")
        st.write(answer)

        st.subheader("Sources")
        for s in sources:
            st.json(s)