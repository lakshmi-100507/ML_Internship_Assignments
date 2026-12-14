Task4_Disease_Prediction.py

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# Patient data: Age, Fever, Cough, Fatigue
X = [
    [25, 1, 1, 1],
    [30, 1, 0, 1],
    [45, 0, 1, 0],
    [50, 1, 1, 1],
    [22, 0, 0, 0],
    [35, 1, 1, 1],
    [60, 0, 1, 0],
    [40, 1, 0, 1],
    [28, 0, 0, 0],
    [55, 1, 1, 1],
    [32, 0, 1, 0],
    [48, 1, 0, 1],
    [65, 0, 0, 0],
    [38, 1, 1, 1],
    [27, 0, 1, 0],
    [52, 1, 1, 1],
    [33, 0, 0, 0],
    [58, 1, 0, 1],
    [42, 0, 1, 0],
    [24, 1, 1, 1]
]

# 1 = Disease possibility, 0 = No disease indication
y = [1, 1, 0, 1, 0, 1, 0, 1, 0, 1,
     0, 1, 0, 1, 0, 1, 0, 1, 0, 1]

# Split the dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Train model
model = RandomForestClassifier(random_state=42)
model.fit(X_train, y_train)

# Test model
predictions = model.predict(X_test)

print("DISEASE PREDICTION SYSTEM")
print("-------------------------")
print("Accuracy:", round(accuracy_score(y_test, predictions), 2))

# Predict a new patient
new_patient = [[30, 1, 1, 1]]
result = model.predict(new_patient)

print("\nNew Patient Prediction:")
if result[0] == 1:
    print("Disease Possibility")
else:
    print("No Disease Indication")
