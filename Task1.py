Task1_Credit_Scoring.py

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.metrics import (
    accuracy_score, precision_score,
    recall_score, f1_score, roc_auc_score
)

# Income, Debt, Late Payments
data = [
    [50000, 10000, 0], [60000, 15000, 1],
    [70000, 12000, 0], [30000, 25000, 4],
    [25000, 20000, 5], [80000, 10000, 0],
    [45000, 30000, 3], [90000, 20000, 0],
    [35000, 28000, 4], [75000, 15000, 1],
    [40000, 35000, 5], [65000, 18000, 1],
    [55000, 12000, 0], [28000, 24000, 4],
    [85000, 14000, 0], [32000, 30000, 5],
    [72000, 16000, 1], [48000, 32000, 3],
    [95000, 10000, 0], [27000, 26000, 5],
    [62000, 14000, 0], [38000, 27000, 4],
    [78000, 13000, 0], [42000, 29000, 3]
]

# Feature engineering: Debt-to-income ratio
X = [[debt / income, late] for income, debt, late in data]

# 1 = Creditworthy, 0 = Not Creditworthy
y = [
    1, 1, 1, 0, 0, 1, 0, 1,
    0, 1, 0, 1, 1, 0, 1, 0,
    1, 0, 1, 0, 1, 0, 1, 0
]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y
)

model = make_pipeline(StandardScaler(), LogisticRegression())
model.fit(X_train, y_train)

predictions = model.predict(X_test)
probabilities = model.predict_proba(X_test)[:, 1]

print("CREDIT SCORING MODEL")
print("--------------------")
print("Accuracy:", round(accuracy_score(y_test, predictions), 2))
print("Precision:", round(precision_score(y_test, predictions, zero_division=0), 2))
print("Recall:", round(recall_score(y_test, predictions, zero_division=0), 2))
print("F1 Score:", round(f1_score(y_test, predictions, zero_division=0), 2))
print("ROC-AUC:", round(roc_auc_score(y_test, probabilities), 2))

# Predict a new person's creditworthiness
new_person = [[12000 / 60000, 1]]
result = model.predict(new_person)

print("\nNew Person Prediction:")
print("Creditworthy" if result[0] == 1 else "Not Creditworthy")
