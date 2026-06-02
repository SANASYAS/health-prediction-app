import joblib
import pandas as pd

model = joblib.load("models/health_model.pkl")


def predict_health_risk(
    glucose,
    haemoglobin,
    cholesterol
):

    risks = []

    # ML prediction
    input_data = pd.DataFrame({
        "blood_glucose_level": [glucose]
    })

    ml_prediction = model.predict(input_data)[0]

    # Diabetes detection
    # Use both model and medical threshold
    if ml_prediction == 1 or glucose >= 126:
        risks.append("Diabetes Risk")

    # Anaemia
    if haemoglobin < 12:
        risks.append("Anaemia Risk")

    # Cholesterol
    if cholesterol > 200:
        risks.append("High Cholesterol Risk")

    if not risks:
        return "Healthy"

    return ", ".join(risks)