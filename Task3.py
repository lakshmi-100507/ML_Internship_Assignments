Task3_Handwritten_Recognition.py

from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# Load handwritten digit dataset
digits = load_digits()

X = digits.data
y = digits.target

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train the model
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# Predict digits
predictions = model.predict(X_test)

# Display results
print("HANDWRITTEN CHARACTER RECOGNITION")
print("--------------------------------")
print("Accuracy:", round(accuracy_score(y_test, predictions), 2))

# Predict a sample digit
result = model.predict([X_test[0]])

print("Actual Digit:", y_test[0])
print("Predicted Digit:", result[0])
