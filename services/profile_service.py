from database.db import get_connection

import os
from werkzeug.utils import secure_filename

PROFILE_UPLOAD = "uploads/profile"

AADHAAR_FOLDER = os.path.join(PROFILE_UPLOAD, "aadhaar")
PAN_FOLDER = os.path.join(PROFILE_UPLOAD, "pan")
PHOTO_FOLDER = os.path.join(PROFILE_UPLOAD, "photos")

os.makedirs(AADHAAR_FOLDER, exist_ok=True)
os.makedirs(PAN_FOLDER, exist_ok=True)
os.makedirs(PHOTO_FOLDER, exist_ok=True)

def save_profile(data):

    conn = get_connection()

    aadhaar = data["aadhaar_file"]
    pan = data["pan_file"]
    photo = data["profile_photo"]

    aadhaar_path = ""
    pan_path = ""
    photo_path = ""

    if aadhaar.filename:

        aadhaar_name = secure_filename(aadhaar.filename)

        aadhaar_path = os.path.join(
            AADHAAR_FOLDER,
            aadhaar_name
        )

        aadhaar.save(aadhaar_path)

    if pan.filename:

        pan_name = secure_filename(pan.filename)

        pan_path = os.path.join(
            PAN_FOLDER,
            pan_name
        )

        pan.save(pan_path)

    if photo.filename:

        photo_name = secure_filename(photo.filename)

        photo_path = os.path.join(
            PHOTO_FOLDER,
            photo_name
        )

        photo.save(photo_path)

    conn.execute(
        """
        INSERT INTO employee_profiles
        (
            employee_id,
            first_name,
            last_name,
            dob,
            gender,
            phone,
            personal_email,
            department,
            reporting_manager,
            office_location,
            joining_date,
            current_address,
            city,
            state,
            pincode,
            emergency_name,
            emergency_relationship,
            emergency_phone,
            aadhaar_number,
            aadhaar_file,
            pan_number,
            pan_file,
            bank_name,
            account_number,
            ifsc,
            qualification,
            college,
            graduation_year,
            blood_group,
            languages,
            profile_photo,
            profile_completed
        )

        VALUES
(
    ?,?,?,?,?,?,?,?,?,?,
    ?,?,?,?,?,?,?,?,?,?,
    ?,?,?,?,?,?,?,?,?,?,
    ?,1
)
        """,

        (

            data["employee_id"],

            data["first_name"],
            data["last_name"],

            data["dob"],
            data["gender"],

            data["phone"],
            data["personal_email"],

            data["department"],
            data["reporting_manager"],
            data["office_location"],
            data["joining_date"],

            data["current_address"],
            data["city"],
            data["state"],
            data["pincode"],

            data["emergency_name"],
            data["emergency_relationship"],
            data["emergency_phone"],

            data["aadhaar_number"],
            aadhaar_path,

            data["pan_number"],
            pan_path,

            data["bank_name"],
            data["account_number"],
            data["ifsc"],

            data["qualification"],
            data["college"],
            data["graduation_year"],

            data["blood_group"],
            data["languages"],

            photo_path

        )

    )

    conn.commit()
    conn.close()


def get_profile(employee_id):

    conn = get_connection()

    profile = conn.execute(
        """
        SELECT *
        FROM employee_profiles
        WHERE employee_id=?
        """,
        (employee_id,)
    ).fetchone()

    conn.close()

    return profile


def profile_completed(employee_id):

    conn = get_connection()

    profile = conn.execute(
        """
        SELECT profile_completed
        FROM employee_profiles
        WHERE employee_id=?
        """,
        (employee_id,)
    ).fetchone()

    conn.close()

    return profile is not None