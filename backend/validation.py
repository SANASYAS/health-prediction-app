from datetime import datetime, date
import re


def validate_patient_data(email, dob, glucose, haemoglobin, cholesterol):
    email = str(email).strip()
    email_pattern = r"^[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}$"

    if not re.fullmatch(email_pattern, email):
        return False, "Please enter a valid email address."

    try:
        dob_date = datetime.strptime(str(dob).strip(), "%Y-%m-%d").date()
        if dob_date > date.today():
            return False, "Date of birth cannot be in the future."
    except ValueError:
        return False, "Invalid date format. Use YYYY-MM-DD."

    if glucose < 0:
        return False, "Glucose value cannot be negative."
    if glucose > 1000:
        return False, "Glucose value seems unrealistic."

    if haemoglobin < 0:
        return False, "Haemoglobin value cannot be negative."
    if haemoglobin > 30:
        return False, "Haemoglobin value seems unrealistic."

    if cholesterol < 0:
        return False, "Cholesterol value cannot be negative."
    if cholesterol > 1000:
        return False, "Cholesterol value seems unrealistic."

    return True, "Validation Successful"