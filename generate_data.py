import pandas as pd
import numpy as np

np.random.seed(42)
n = 500

df = pd.DataFrame({
    'department':        np.random.choice(['Sales','HR','Operations','IT','Finance'], n),
    'employees':         np.random.randint(5, 100, n),
    'monthly_revenue':   np.random.randint(50000, 500000, n),
    'monthly_expenses':  np.random.randint(30000, 400000, n),
    'overtime_hours':    np.random.randint(0, 200, n),
    'process_errors':    np.random.randint(0, 50, n),
    'customer_complaints': np.random.randint(0, 30, n),
    'tech_tools_used':   np.random.randint(1, 10, n),
})


df['profit_margin'] = (
    (df['monthly_revenue'] - df['monthly_expenses']) / df['monthly_revenue'] * 100
).round(2)


df['inefficiency_score'] = (
    (df['overtime_hours'] * 0.3) +
    (df['process_errors'] * 0.5) +
    (df['customer_complaints'] * 0.4) -
    (df['tech_tools_used'] * 0.8)
).round(2)


df['needs_optimization'] = (df['inefficiency_score'] > df['inefficiency_score'].median()).astype(int)

df.to_csv('business_data.csv', index=False)
print("Done! business_data.csv created")
print(df.head())
