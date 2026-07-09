from pathlib import Path
import sqlite3

DB_PATH = "database/nexus.db"

def get_connection():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn

def init_db():

    if Path(DB_PATH).exists():

        print("✅ Using Existing Database")

        return

    conn = get_connection()

    with open("database/schema.sql") as f:
        conn.executescript(f.read())

    conn.commit()
    conn.close()

    print("✅ Database Created")