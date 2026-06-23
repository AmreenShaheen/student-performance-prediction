import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score

# -------------------
# LOAD DATA
# -------------------
df = pd.read_csv("../data/StudentsPerformance.csv")

# -------------------
# CREATE TARGET
# -------------------
df["avg_score"] = (
    df["math score"] +
    df["reading score"] +
    df["writing score"]
) / 3

def label(score):
    if score < 50:
        return 0  # LOW
    elif score < 75:
        return 1  # MEDIUM
    else:
        return 2  # HIGH

df["performance"] = df["avg_score"].apply(label)

# -------------------
# KEEP ONLY REAL FEATURES
# -------------------
df = df[[
    "math score",
    "reading score",
    "writing score",
    "test preparation course",
    "performance"
]]

# -------------------
# ENCODE ONLY TEST PREP
# -------------------
le = LabelEncoder()
df["test preparation course"] = le.fit_transform(df["test preparation course"])

encoders = {"test preparation course": le}

# -------------------
# SPLIT DATA
# -------------------
X = df.drop("performance", axis=1)
y = df["performance"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)

# -------------------
# MODEL
# -------------------
model = RandomForestClassifier(
    n_estimators=200,
    random_state=42
)

model.fit(X_train, y_train)

# -------------------
# EVALUATION
# -------------------
y_pred = model.predict(X_test)

print("Accuracy:", accuracy_score(y_test, y_pred))
print(classification_report(y_test, y_pred))

# -------------------
# SAVE
# -------------------
joblib.dump(model, "../model/student_model.pkl")
joblib.dump(encoders, "../model/encoder.pkl")

print("Model saved successfully")