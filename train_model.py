import pandas as pd
import numpy as np
import pickle
from sklearn.model_selection import train_test_split
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, classification_report

df = pd.read_csv('business_data.csv')


le = LabelEncoder()
df['department_enc'] = le.fit_transform(df['department'])

features = [
    'department_enc', 'employees', 'monthly_revenue',
    'monthly_expenses', 'overtime_hours', 'process_errors',
    'customer_complaints', 'tech_tools_used', 'profit_margin'
]

X = df[features]
y = df['needs_optimization']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = GradientBoostingClassifier(
    n_estimators=150,
    learning_rate=0.1,
    max_depth=4,
    random_state=42
)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
acc = accuracy_score(y_test, y_pred)
print(f"\nModel Accuracy: {acc*100:.2f}%")
print(classification_report(y_test, y_pred))


with open('model.pkl', 'wb') as f:
    pickle.dump(model, f)
with open('encoder.pkl', 'wb') as f:
    pickle.dump(le, f)

print("\nModel saved!")
