import bcrypt
from database.db import get_connection


def hash_password(password):
    return bcrypt.hashpw(
        password.encode(),
        bcrypt.gensalt()
    ).decode()


def verify_password(password, hashed):
    return bcrypt.checkpw(
        password.encode(),
        hashed.encode()
    )


def create_company(
    company_name,
    company_email,
    company_domain,
    industry,
    hr_name,
    hr_email,
    hr_phone,
    password
):

    conn = get_connection()

    existing = conn.execute(
        """
        SELECT id
        FROM companies
        WHERE company_email = ?
        """,
        (company_email,)
    ).fetchone()

    if existing:
        conn.close()
        return False

    password_hash = hash_password(password)

    conn.execute(
        """
        INSERT INTO companies (
            company_name,
            company_email,
            company_domain,
            industry,
            hr_name,
            hr_email,
            hr_phone,
            password_hash
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            company_name,
            company_email,
            company_domain,
            industry,
            hr_name,
            hr_email,
            hr_phone,
            password_hash
        )
    )

    conn.commit()
    conn.close()

    return True


def login_company(email, password):
    conn = get_connection()

    company = conn.execute(
        """
        SELECT * FROM companies
        WHERE company_email = ?
        """,
        (email,)
    ).fetchone()

    conn.close()

    if not company:
        return None

    if verify_password(
        password,
        company["password_hash"]
    ):
        return company

    return None


def get_company(company_id):

    conn = get_connection()

    company = conn.execute(
        """
        SELECT *
        FROM companies
        WHERE id = ?
        """,
        (company_id,)
    ).fetchone()

    conn.close()

    return company


def update_company(
    company_id,
    company_name,
    company_email,
    company_domain,
    industry
):

    conn = get_connection()

    conn.execute(
        """
        UPDATE companies
        SET
            company_name = ?,
            company_email = ?,
            company_domain = ?,
            industry = ?
        WHERE id = ?
        """,
        (
            company_name,
            company_email,
            company_domain,
            industry,
            company_id
        )
    )

    conn.commit()
    conn.close()


def change_company_password(
    company_id,
    current_password,
    new_password
):

    conn = get_connection()

    company = conn.execute(
        """
        SELECT password_hash
        FROM companies
        WHERE id = ?
        """,
        (company_id,)
    ).fetchone()

    if not company:
        conn.close()
        return False

    if not verify_password(
        current_password,
        company["password_hash"]
    ):
        conn.close()
        return False

    new_hash = hash_password(new_password)

    conn.execute(
        """
        UPDATE companies
        SET password_hash = ?
        WHERE id = ?
        """,
        (
            new_hash,
            company_id
        )
    )

    conn.commit()
    conn.close()

    return True


def delete_company(company_id):

    conn = get_connection()

    conn.execute(
        "DELETE FROM employees WHERE company_id=?",
        (company_id,)
    )

    conn.execute(
        "DELETE FROM documents WHERE company_id=?",
        (company_id,)
    )

    conn.execute(
        "DELETE FROM companies WHERE id=?",
        (company_id,)
    )

    conn.commit()
    conn.close()

def update_company_hr(
    company_id,
    hr_name,
    hr_email,
    hr_phone
):

    conn = get_connection()

    conn.execute(
        """
        UPDATE companies
        SET
            hr_name = ?,
            hr_email = ?,
            hr_phone = ?
        WHERE id = ?
        """,
        (
            hr_name,
            hr_email,
            hr_phone,
            company_id
        )
    )

    conn.commit()
    conn.close()