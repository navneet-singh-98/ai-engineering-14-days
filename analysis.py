import pandas as pd
from sqlalchemy import create_engine

engine = create_engine("sqlite:///business.db")

product_query = """SELECT product,sum(revenue) as total_revenue 
from sales 
group by product
order by total_revenue desc"""
product_df = pd.read_sql(product_query,engine)
print("--- Product Revenue ---")
print(product_df)

month_query = """ SELECT strftime('%Y-%m',date) as month,sum(revenue) as total_revenue
from sales 
group by month
order by total_revenue desc"""
df_month = pd.read_sql(month_query,engine)
print("----Monthly Rvenue-----")
print(df_month)