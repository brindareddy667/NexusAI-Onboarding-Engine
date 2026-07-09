import random
import string

from werkzeug.security import generate_password_hash

from database.db import get_connection


def generate_temp_password():

    number = random.randint(
        1000,
        9999
    )

    return f"Nexus@{number}"


def create_employee(
    company_id,
    full_name,
    email,
    role
):

    conn = get_connection()

    existing = conn.execute(
        """
        SELECT id
        FROM employees
        WHERE email = ?
        """,
        (email,)
    ).fetchone()

    if existing:
        conn.close()
        return None

    temp_password = generate_temp_password()

    password_hash = generate_password_hash(
        temp_password
    )

    conn.execute(
        """
        INSERT INTO employees
        (
            company_id,
            full_name,
            email,
            password_hash,
            role
        )
        VALUES
        (?, ?, ?, ?, ?)
        """,
        (
            company_id,
            full_name,
            email,
            password_hash,
            role
        )
    )

    conn.commit()
    conn.close()

    return temp_password

def get_company_employees(company_id):

    conn = get_connection()

    employees = conn.execute(
        """
        SELECT *
        FROM employees
        WHERE company_id = ?
        ORDER BY id DESC
        """,
        (company_id,)
    ).fetchall()

    conn.close()

    return employees

def get_company_documents(company_id):

    conn = get_connection()

    docs = conn.execute(
        """
        SELECT *
        FROM knowledge_base
        WHERE company_id=?
        ORDER BY uploaded_at DESC
        """,
        (company_id,)
    ).fetchall()

    conn.close()

    return docs

def get_assessment_count(company_id):

    conn = get_connection()

    count = conn.execute(
        """
        SELECT COUNT(*)
        FROM assessments a
        JOIN employees e
            ON a.employee_id = e.id
        WHERE e.company_id = ?
        """,
        (company_id,)
    ).fetchone()[0]

    conn.close()

    return count

def get_assessment_results(company_id):

    conn = get_connection()

    results = conn.execute(
        """
        SELECT

            e.id,
            e.full_name,
            e.role,
            e.status,

            (
                SELECT score
                FROM assessments
                WHERE employee_id=e.id
                ORDER BY id DESC
                LIMIT 1
            ) AS score,

            (
                SELECT completed_at
                FROM assessments
                WHERE employee_id=e.id
                ORDER BY id DESC
                LIMIT 1
            ) AS completed_at

        FROM employees e

        WHERE e.company_id=?

        ORDER BY e.full_name
        """,
        (company_id,)
    ).fetchall()

    conn.close()

    return results

def get_employee_profile(employee_id):

    conn = get_connection()

    profile = conn.execute(
        """
        SELECT

            e.*,
            p.*

        FROM employees e

        INNER JOIN employee_profiles p

            ON e.id = p.employee_id

        WHERE e.id = ?
        """,
        (employee_id,)
    ).fetchone()

    conn.close()

    return profile

from database.db import get_connection

def get_employee_latest_assessment(employee_id):

    conn = get_connection()

    assessment = conn.execute(
        """
        SELECT *
        FROM assessments
        WHERE employee_id=?
        ORDER BY id DESC
        LIMIT 1
        """,
        (employee_id,)
    ).fetchone()

    if not assessment:

        conn.close()
        return None

    questions = conn.execute(
        """
        SELECT *
        FROM assessment_questions
        WHERE assessment_id=?
        ORDER BY id
        """,
        (assessment["id"],)
    ).fetchall()

    conn.close()

    return {

        "assessment": assessment,

        "questions": questions

    }

def get_completion_percentage(company_id):

    conn = get_connection()

    total = conn.execute(
        """
        SELECT COUNT(*)
        FROM employees
        WHERE company_id = ?
        """,
        (company_id,)
    ).fetchone()[0]

    completed = conn.execute(
        """
        SELECT COUNT(*)
        FROM employees
        WHERE company_id = ?
        AND status = 'ONBOARDING_COMPLETED'
        """,
        (company_id,)
    ).fetchone()[0]

    conn.close()

    if total == 0:
        return 0

    return round((completed / total) * 100)