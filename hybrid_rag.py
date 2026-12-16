import os
import re
import numpy as np
from dotenv import load_dotenv
from groq import Groq
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer, CrossEncoder
from sklearn.metrics.pairwise import cosine_similarity

# 1. Load Groq LLM client
load_dotenv()
client = Groq(api_key=os.getenv("GROQ_API_KEY"))

# 2. Load Embedding Model (Bi-Encoder) + Reranker Model (Cross-Encoder)
print("Loading embedding and reranker models...")
embed_model = SentenceTransformer("all-MiniLM-L6-v2")
reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")

# 3. Read and chunk the document
with open("q1_report.txt", "r") as f:
    text = f.read()

chunks = [chunk.strip() for chunk in text.split("\n\n") if chunk.strip()]
print(f"Indexed {len(chunks)} chunks.\n")

# 4. Build Dense Vector Index (Semantic)
chunk_embeddings = embed_model.encode(chunks)

# 5. Build Sparse Keyword Index (BM25)
def tokenize(text: str):
    return re.findall(r"\w+", text.lower())

tokenized_chunks = [tokenize(chunk) for chunk in chunks]
bm25 = BM25Okapi(tokenized_chunks)

def hybrid_retrieve_and_rerank(question: str, candidate_k: int = 4, final_k: int = 2):
    # --- A. Semantic Search Ranking ---
    q_emb = embed_model.encode([question])
    sem_scores = cosine_similarity(q_emb, chunk_embeddings)[0]
    sem_ranks = np.argsort(sem_scores)[::-1]

    # --- B. Keyword Search (BM25) Ranking ---
    q_tokens = tokenize(question)
    bm25_scores = bm25.get_scores(q_tokens)
    bm25_ranks = np.argsort(bm25_scores)[::-1]

    # --- C. Reciprocal Rank Fusion (RRF) to merge both lists ---
    rrf_scores = {}
    k_constant = 60  # Standard RRF smoothing constant
    for rank, idx in enumerate(sem_ranks):
        rrf_scores[idx] = rrf_scores.get(idx, 0) + 1 / (k_constant + rank + 1)
    for rank, idx in enumerate(bm25_ranks):
        rrf_scores[idx] = rrf_scores.get(idx, 0) + 1 / (k_constant + rank + 1)

    # Pick top candidate_k chunks from Hybrid Search
    hybrid_top_indices = sorted(rrf_scores, key=rrf_scores.get, reverse=True)[:candidate_k]
    candidate_chunks = [chunks[i] for i in hybrid_top_indices]

    # --- D. Cross-Encoder Reranking ---
    # Pairs the question with each candidate chunk so the model reads them together
    pairs = [[question, chunk] for chunk in candidate_chunks]
    rerank_scores = reranker.predict(pairs)

    # Sort candidates by Cross-Encoder score and keep top final_k
    reranked_order = np.argsort(rerank_scores)[::-1][:final_k]

    print(f"Question: {question}")
    print("\n--- Top Reranked Context ---")
    final_chunks = []
    for idx in reranked_order:
        score = rerank_scores[idx]
        chunk_text = candidate_chunks[idx]
        print(f"[Rerank Score: {score:.3f}] {chunk_text}\n")
        final_chunks.append(chunk_text)

    return "\n\n".join(final_chunks)

def ask_copilot(question: str):
    context = hybrid_retrieve_and_rerank(question)

    system_prompt = """
    You are a strict Business Intelligence assistant.
    Answer the user's question using ONLY the provided context.
    Cite exact policy IDs, SKUs, or partner codes when present.
    """

    response = client.chat.completions.create(
        model="openai/gpt-oss-120b",
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}"}
        ],
        temperature=0
    )

    print("--- AI Answer ---")
    print(response.choices[0].message.content.strip())
    print("-" * 60)

# Test 1: Exact code/SKU query (where keyword BM25 + reranking excels!)
ask_copilot("Which partner code is associated with West region, and what policy governs Q2 discounts?")

# Test 2: Multi-chunk SKU query
ask_copilot("What happened with SKU-M99 in Q1 and what warranty covers it?")