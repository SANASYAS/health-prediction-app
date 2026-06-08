import re
from datetime import datetime, date

def validate_patient_data(email, dob_str, glucose, haemoglobin, cholesterol):
    """
    Strict validation layer for patient vitals, email formats, and calendar dates.
    Returns (is_valid: bool, error_message: str)
    """
    
    cleaned_email = str(email).strip().lower()
    
    if not cleaned_email:
        return False, "Email address field cannot be left blank."
        

    email_regex = r"^[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}$"
    if not re.match(email_regex, cleaned_email):
        return False, f"Invalid Email Format: '{email}' lacks standard mailbox structuring or a valid domain extension."

    
    if ".." in cleaned_email or ".@" in cleaned_email or "@." in cleaned_email:
        return False, f"Invalid Email Structure: '{email}' contains sequential or misplaced period separators."

    
    if not dob_str:
        return False, "Date of Birth field is required."
        
    try:
        if "-" in dob_str:
            parsed_date = datetime.strptime(dob_str.strip(), "%Y-%m-%d").date()
        elif "." in dob_str:
            parsed_date = datetime.strptime(dob_str.strip(), "%d.%m.%Y").date()
        else:
            parsed_date = datetime.strptime(dob_str.strip(), "%Y/%m/%d").date()
    except ValueError:
        return False, f"Calendar Range Error: The provided date '{dob_str}' does not exist on the calendar"

    if parsed_date > date.today():
        return False, f"Predictive Date Error: Date of Birth '{dob_str}' cannot be set in the future."

    try:
        float_glucose = float(glucose)
        float_hb = float(haemoglobin)
        float_chol = float(cholesterol)
    except (ValueError, TypeError):
        return False, "Structural Metric Error: Vitals measurements must be configured as numeric sequences."

    if float_glucose < 0 or float_hb < 0 or float_chol < 0:
        return False, "Physiological Domain Error: Blood vital limits cannot register below zero values."

    return True, "Valid"