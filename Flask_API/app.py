from flask import Flask, request, jsonify
import pandas as pd
import joblib

app = Flask(__name__)
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH = os.path.join(BASE_DIR, "..", "model", "student_model.pkl")
ENCODER_PATH = os.path.join(BASE_DIR, "..", "model", "encoder.pkl")

model = joblib.load(MODEL_PATH)
encoders = joblib.load(ENCODER_PATH)


labels = {
    0: "LOW",
    1: "MEDIUM",
    2: "HIGH"
}

@app.route("/")
def home():
    return "Student Performance Prediction API Running"

@app.route("/predict", methods=["POST"])
def predict():

    data = request.json
    df = pd.DataFrame([data])

    # Encode test preparation course only
    if "test preparation course" in encoders:
        df["test preparation course"] = encoders["test preparation course"].transform(
            df["test preparation course"]
        )

    prediction = model.predict(df)[0]

    return jsonify({
        "performance": labels[prediction]
    })

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)