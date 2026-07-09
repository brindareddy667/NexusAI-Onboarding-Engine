from werkzeug.security import (
    check_password_hash,
    generate_password_hash
)

from database.db import get_connection



def login_employee(email, password):

    conn = get_connection()

    employee = conn.execute(
        """
        SELECT *
        FROM employees
        WHERE email = ?
        """,
        (email,)
    ).fetchone()

    conn.close()

    print("EMAIL:", email)

    if employee:
        print("FOUND EMPLOYEE")
        print(employee["email"])
        print(employee["password_hash"])
        print("PASSWORD CHECK:",
              check_password_hash(
                    employee["password_hash"],
                    password
              )
        )
    else:
        print("EMPLOYEE NOT FOUND")

    if not employee:
        return None

    if not check_password_hash(
        employee["password_hash"],
        password
    ):
        return None

    return employee


def change_employee_password(
    employee_id,
    new_password
):

    conn = get_connection()

    conn.execute(
        """
        UPDATE employees
        SET
            password_hash = ?,
            first_login = 0,
            status = 'ACTIVE'
        WHERE id = ?
        """,
        (
            generate_password_hash(
                new_password
            ),
            employee_id
        )
    )

    conn.commit()
    conn.close()


def get_employee(employee_id):

    conn = get_connection()

    employee = conn.execute(
        """
        SELECT

            employees.*,

            employee_profiles.first_name,
            employee_profiles.last_name,
            employee_profiles.dob,
            employee_profiles.gender,
            employee_profiles.phone,
            employee_profiles.personal_email,
            employee_profiles.department,
            employee_profiles.reporting_manager,
            employee_profiles.office_location,
            employee_profiles.joining_date,
            employee_profiles.current_address,
            employee_profiles.city,
            employee_profiles.state,
            employee_profiles.pincode,
            employee_profiles.emergency_name,
            employee_profiles.emergency_relationship,
            employee_profiles.emergency_phone,
            employee_profiles.aadhaar_number,
            employee_profiles.aadhaar_file,
            employee_profiles.pan_number,
            employee_profiles.pan_file,   
            employee_profiles.bank_name,
            employee_profiles.account_number,
            employee_profiles.ifsc,
            employee_profiles.qualification,
            employee_profiles.college,
            employee_profiles.graduation_year,
            employee_profiles.blood_group,
            employee_profiles.languages,
            employee_profiles.profile_photo,
            employee_profiles.profile_completed,

            (
                SELECT score
                FROM assessments
                WHERE employee_id = employees.id
                ORDER BY id DESC
                LIMIT 1
            ) AS assessment_score

        FROM employees

        LEFT JOIN employee_profiles
        ON employees.id = employee_profiles.employee_id

        WHERE employees.id = ?
        """,
        (employee_id,)
    ).fetchone()

    conn.close()

    return employee

def upload_resume(
    employee_id,
    path
):

    conn = get_connection()

    conn.execute(
        """
        UPDATE employees
SET
    resume_path = ?,
    resume_uploaded = 1,
    status = 'ROADMAP_IN_PROGRESS'
WHERE id = ?
        """,
        (
            path,
            employee_id
        )
    )

    conn.commit()
    conn.close()


def update_employee(
    employee_id,
    full_name,
    email
):

    conn = get_connection()

    conn.execute(
        """
        UPDATE employees
        SET
            full_name = ?,
            email = ?
        WHERE id = ?
        """,
        (
            full_name,
            email,
            employee_id
        )
    )

    conn.commit()
    conn.close()


