import pandas as pd
from sqlalchemy import create_engine
df = pd.read_csv("sales.csv")
df["date"] = pd.to_datetime(df["date"])
df["region"] = df["region"].str.strip()
engine = create_engine("sqlite:///business.db")
df.to_sql("sales",engine,if_exists="replace",index=False)

query = """ SELECT region , sum(revenue) as total_revenue
from sales 
group by region
order by total_revenue desc """
result = pd.read_sql(query,engine)
print(result)