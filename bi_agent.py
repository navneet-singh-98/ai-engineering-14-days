import os
import re
import json
import numpy as np
import pandas as pd
from sqlalchemy import create_engine
from dotenv import load_dotenv
from groq import Groq
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer, CrossEncoder
from sklearn.metrics.pairwise import cosine_similarity

# 1. Setup LLM & Database
load_dotenv()
client = Groq(api_key=os.getenv("GROQ_API_KEY"))
engine = create_engine("sqlite:///business.db")

# 2. Setup Hybrid RAG Index (from Day 4)
print("Initializing BI Agent tools...")
embed_model = SentenceTransformer("all-MiniLM-L6-v2")
reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")

with open("q1_report.txt", "r") as f:
    chunks = [c.strip() for c in f.read().split("\n\n") if c.strip()]

chunk_embeddings = embed_model.encode(chunks)

def tokenize(text: str):
    return re.findall(r"\w+", text.lower())

bm25 = BM25Okapi([tokenize(c) for c in chunks])

# --- TOOL 1: Execute SQL on business.db ---
def query_sales_database(sql_query: str) -> str:
    """Runs a read-only SQLite query against the 'sales' table."""
    print(f"  [Tool Call -> SQL] Running: {sql_query}")
    try:
        # Basic safety check: only allow SELECT queries
        if not sql_query.strip().upper().startswith("SELECT"):
            return "Error: Only SELECT queries are allowed."
        df = pd.read_sql(sql_query, engine)
        return df.to_string(index=False)
    except Exception as e:
        return f"SQL Error: {str(e)}"

# --- TOOL 2: Search Q1 Executive Report (Hybrid + Rerank) ---
def search_business_reports(search_query: str) -> str:
    """Searches q1_report.txt using Hybrid Search + Cross-Encoder Reranking."""
    print(f"  [Tool Call -> RAG] Searching: '{search_query}'")
    q_emb = embed_model.encode([search_query])
    sem_ranks = np.argsort(cosine_similarity(q_emb, chunk_embeddings)[0])[::-1]
    bm25_ranks = np.argsort(bm25.get_scores(tokenize(search_query)))[::-1]

    rrf_scores = {}
    for rank, idx in enumerate(sem_ranks):
        rrf_scores[idx] = rrf_scores.get(idx, 0) + 1 / (60 + rank + 1)
    for rank, idx in enumerate(bm25_ranks):
        rrf_scores[idx] = rrf_scores.get(idx, 0) + 1 / (60 + rank + 1)

    top_candidates = [chunks[i] for i in sorted(rrf_scores, key=rrf_scores.get, reverse=True)[:4]]
    rerank_scores = reranker.predict([[search_query, c] for c in top_candidates])
    best_indices = np.argsort(rerank_scores)[::-1][:2]

    return "\n\n".join([top_candidates[i] for i in best_indices])

# 3. Describe the tools to the LLM (JSON Schema)
tools = [
    {
        "type": "function",
        "function": {
            "name": "query_sales_database",
            "description": (
                "Execute a SQLite SELECT query on the 'sales' table to get exact numbers, "
                "revenue, dates, regions, or products. Columns: order_id, date, region, product, revenue."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "sql_query": {
                        "type": "string",
                        "description": "Valid SQLite SELECT query."
                    }
                },
                "required": ["sql_query"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "search_business_reports",
            "description": (
                "Search executive Q1 reports for qualitative reasons, explanations, "
                "SKUs, partner codes, warranties, margins, and discount policies."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "search_query": {
                        "type": "string",
                        "description": "Keywords or question to search in the business report."
                    }
                },
                "required": ["search_query"]
            }
        }
    }
]

available_functions = {
    "query_sales_database": query_sales_database,
    "search_business_reports": search_business_reports
}

# 4. The Agent Loop (Reason -> Act -> Observe -> Answer)
def run_bi_agent(user_question: str):
    print(f"\n==========================================")
    print(f"User Question: {user_question}")
    print(f"==========================================")

    messages = [
        {
            "role": "system",
            "content": (
                "You are an autonomous Business Intelligence Copilot. "
                "Use query_sales_database for exact numbers/metrics and search_business_reports "
                "for explanations, policies, or reasons. You can call multiple tools before answering."
            )
        },
        {"role": "user", "content": user_question}
    ]

    # Allow up to 5 reasoning steps
    for step in range(5):
        response = client.chat.completions.create(
            model="openai/gpt-oss-120b",
            messages=messages,
            tools=tools,
            tool_choice="auto",
            temperature=0
        )

        msg = response.choices[0].message
        messages.append(msg)

        # If the LLM did NOT call any tools, it has its final answer!
        if not msg.tool_calls:
            print("\n--- Final Copilot Answer ---")
            print(msg.content.strip())
            return

        # Execute every tool the LLM requested
        for tool_call in msg.tool_calls:
            fn_name = tool_call.function.name
            fn_args = json.loads(tool_call.function.arguments)
            tool_result = available_functions[fn_name](**fn_args)

            # Send the tool output back into the conversation memory
            messages.append({
                "role": "tool",
                "tool_call_id": tool_call.id,
                "name": fn_name,
                "content": str(tool_result)
            })

# Test 1: Compound question requiring BOTH SQL + RAG!
run_bi_agent("Which region had the lowest Mobile revenue in February 2026, what was the exact revenue, and why did it drop?")

# Test 2: Policy + Revenue question
run_bi_agent("What is our total Laptop revenue across all months, and what is our gross margin and Q2 discount cap for Laptops?")