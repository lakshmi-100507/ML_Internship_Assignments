Task2_Emotion_Recognition.py


from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# Sample audio features:
# [Pitch, Energy, Speech Duration]

X = [
    [80, 20, 3], [85, 25, 4], [90, 30, 3],
    [100, 35, 4], [95, 32, 3], [110, 40, 4],
    [40, 10, 5], [45, 12, 6], [50, 15, 5],
    [55, 18, 6], [60, 16, 5], [48, 13, 4],
    [150, 60, 2], [160, 65, 2], [170, 70, 3],
    [180, 75, 2], [155, 68, 3], [175, 72, 2]
]

# 0 = Sad, 1 = Happy, 2 = Angry
y = [
    1, 1, 1, 1, 1, 1,
    0, 0, 0, 0, 0, 0,
    2, 2, 2, 2, 2, 2
]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y
)

model = RandomForestClassifier(random_state=42)
model.fit(X_train, y_train)

predictions = model.predict(X_test)

print("EMOTION RECOGNITION FROM SPEECH")
print("--------------------------------")
print("Accuracy:", round(accuracy_score(y_test, predictions), 2))

# Predict emotion from sample audio features
new_audio = [[85, 25, 3]]
result = model.predict(new_audio)[0]

emotions = ["Sad", "Happy", "Angry"]

print("Predicted Emotion:", emotions[result])
