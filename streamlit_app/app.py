import streamlit as st
import requests

st.title("🎓 Student Performance Predictor")

st.markdown("Enter student details to predict performance level")

# ------------------------
# INPUTS
# ------------------------
math = st.number_input("Math Score", min_value=0, max_value=100, value=50)
reading = st.number_input("Reading Score", min_value=0, max_value=100, value=50)
writing = st.number_input("Writing Score", min_value=0, max_value=100, value=50)

test_prep = st.selectbox(
    "Test Preparation Course",
    ["none", "completed"]
)

# ------------------------
# PREDICT BUTTON
# ------------------------
if st.button("Predict Performance"):

    payload = {
        "math score": math,
        "reading score": reading,
        "writing score": writing,
        "test preparation course": test_prep
    }

    try:
        response = requests.post(
            "http://127.0.0.1:5000/predict",
            json=payload
        )

        result = response.json()["performance"]

        if result == "HIGH":
            st.success(f"🎉 Predicted Performance: {result}")
        elif result == "MEDIUM":
            st.warning(f"⚠ Predicted Performance: {result}")
        else:
            st.error(f"📉 Predicted Performance: {result}")

    except Exception as e:
        st.error(f"Error connecting to API: {e}")