import os
import pandas as pd
from sqlalchemy import create_engine
from dotenv import load_dotenv
from groq import Groq
load_dotenv()
client = Groq(api_key=os.getenv("GROQ_API_KEY"))
engine = create_engine("sqlite:///business.db")
system_prompt = """
You are an expert SQLite data analyst.
You have access to a SQLite database with one table named 'sales'.
Columns:
- order_id (INTEGER)
- date (TEXT in 'YYYY-MM-DD HH:MM:SS' format)
- region (TEXT: 'South', 'North', 'East', 'West')
- product (TEXT: 'Laptop', 'Mobile', 'Tablet')
- revenue (INTEGER)

Rules:
- Return ONLY the raw SQLite SQL query.
- Do NOT include markdown formatting like ```sql or explanations.
"""

def ask_database(question : str):
    print(f"\nQuestion :{question}")
    response = client.chat.completions.create(model="openai/gpt-oss-120b",messages = [{"role": "system", "content": system_prompt},{"role": "user", "content": question}],temperature=0)
    sql_query = response.choices[0].message.content.strip()
    print(f"Generated SQL:\n{sql_query}\n")

    result_df = pd.read_sql(sql_query,engine)
    print("Answer:")
    print(result_df)

ask_database("Which region generated the highest total revenue, and by how much?")