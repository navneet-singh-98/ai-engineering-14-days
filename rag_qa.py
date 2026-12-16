import os
import numpy as np
from dotenv import load_dotenv
from groq import Groq
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

# 1. Load Groq LLM client
load_dotenv()
client = Groq(api_key=os.getenv("GROQ_API_KEY"))

# 2. Load a lightweight local Embedding Model
print("Loading embedding model...")
embed_model = SentenceTransformer("all-MiniLM-L6-v2")

# 3. Read and chunk the document (splitting by paragraph)
with open("q1_report.txt", "r") as f:
    text = f.read()

chunks = [chunk.strip() for chunk in text.split("\n\n") if chunk.strip()]
print(f"Loaded {len(chunks)} document chunks.\n")

# 4. Convert all document chunks into numerical vectors (embeddings)
chunk_embeddings = embed_model.encode(chunks)

def ask_documents(question: str, top_k: int = 2):
    print(f"Question: {question}")
    
    # 5. Convert the user's question into a vector
    question_embedding = embed_model.encode([question])
    
    # 6. Calculate Cosine Similarity between question and every chunk
    similarities = cosine_similarity(question_embedding, chunk_embeddings)[0]
    
    # 7. Get the indices of the top_k most relevant chunks
    top_indices = np.argsort(similarities)[::-1][:top_k]
    
    retrieved_chunks = []
    print("\n--- Retrieved Context ---")
    for idx in top_indices:
        score = similarities[idx]
        print(f"[Score: {score:.3f}] {chunks[idx]}\n")
        retrieved_chunks.append(chunks[idx])
    
    context = "\n\n".join(retrieved_chunks)
    
    # 8. Send retrieved context + question to Groq LLM
    system_prompt = """
    You are a strict Business Intelligence assistant.
    Answer the user's question using ONLY the provided context.
    If the answer is not in the context, say "I don't have enough information in the report to answer that."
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
    print("-" * 50)

# Test 1: Question answered by the report
ask_documents("Why did North region Mobile revenue drop in February?")

# Test 2: Question NOT in the report (testing hallucination defense!)
ask_documents("What was our marketing budget for TV ads in Q1?")