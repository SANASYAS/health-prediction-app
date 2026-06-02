from backend.database import get_connection

# =========================
# CREATE
# =========================

def add_patient(
    full_name,
    dob,
    email,
    glucose,
    haemoglobin,
    cholesterol,
    prediction,
    remarks
):
    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute(
        """
        INSERT INTO patients
        (
            full_name,
            dob,
            email,
            glucose,
            haemoglobin,
            cholesterol,
            prediction,
            remarks
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            full_name,
            dob,
            email,
            glucose,
            haemoglobin,
            cholesterol,
            prediction,
            remarks
        )
    )

    conn.commit()
    conn.close()


# =========================
# READ ALL
# =========================

def get_all_patients():

    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute(
        """
        SELECT *
        FROM patients
        ORDER BY id DESC
        """
    )

    patients = cursor.fetchall()

    conn.close()

    return patients


# =========================
# READ ONE
# =========================

def get_patient_by_id(patient_id):

    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute(
        """
        SELECT *
        FROM patients
        WHERE id = ?
        """,
        (patient_id,)
    )

    patient = cursor.fetchone()

    conn.close()

    return patient


# =========================
# GET IDS
# =========================

def get_patient_ids():

    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute(
        """
        SELECT id
        FROM patients
        ORDER BY id
        """
    )

    ids = [row[0] for row in cursor.fetchall()]

    conn.close()

    return ids


# =========================
# UPDATE
# =========================

def update_patient(
    patient_id,
    full_name,
    dob,
    email,
    glucose,
    haemoglobin,
    cholesterol,
    prediction,
    remarks
):

    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute(
        """
        UPDATE patients
        SET
            full_name = ?,
            dob = ?,
            email = ?,
            glucose = ?,
            haemoglobin = ?,
            cholesterol = ?,
            prediction = ?,
            remarks = ?
        WHERE id = ?
        """,
        (
            full_name,
            dob,
            email,
            glucose,
            haemoglobin,
            cholesterol,
            prediction,
            remarks,
            patient_id
        )
    )

    conn.commit()
    conn.close()


# =========================
# DELETE
# =========================

def delete_patient(patient_id):

    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute(
        """
        DELETE FROM patients
        WHERE id = ?
        """,
        (patient_id,)
    )

    conn.commit()
    conn.close()


# =========================
# SEARCH BY EMAIL
# =========================

def get_patient_by_email(email):

    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute(
        """
        SELECT *
        FROM patients
        WHERE email = ?
        """,
        (email,)
    )

    patient = cursor.fetchone()

    conn.close()

    return patient


# =========================
# TOTAL
# =========================

def get_total_patients():

    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute(
        """
        SELECT COUNT(*)
        FROM patients
        """
    )

    total = cursor.fetchone()[0]

    conn.close()

    return total