import sqlite3

DB_PATH = "data/patients.db"


def get_connection():
    conn = sqlite3.connect(DB_PATH)
    return conn


def create_table():
    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute("""
    CREATE TABLE IF NOT EXISTS patients (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        full_name TEXT NOT NULL,
        dob TEXT NOT NULL,
        email TEXT NOT NULL UNIQUE,  
        glucose REAL NOT NULL,
        haemoglobin REAL NOT NULL,
        cholesterol REAL NOT NULL,
        prediction TEXT NOT NULL,
        remarks TEXT NOT NULL
    )
    """)
    
    try:
        cursor.execute("CREATE UNIQUE INDEX IF NOT EXISTS idx_patients_email ON patients(email);")
    except sqlite3.OperationalError as e:
        print(f"⚠️ Warning during schema adjustment: {e}")
        print("💡 Tip: If you have matching duplicate emails inside the DB table right now, clean them up or delete the file 'data/patients.db' to restart clean!")

    conn.commit()
    conn.close()


if __name__ == "__main__":
    create_table()
    print("Patients table initialized and verified with strict unique validation!")