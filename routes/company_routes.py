from flask import (
    Blueprint,
    render_template,
    session,
    redirect
)

company_bp = Blueprint(
    "company",
    __name__
)

from flask import (
    request,
    jsonify
)

from services.company_service import (
    create_employee,
    get_company_employees
)

from flask import session, flash, redirect

from services.knowledge_service import (
    upload_document,
    get_documents,
    delete_document
)

from services.auth_service import (
    update_company,
    update_company_hr,
    change_company_password,
    delete_company,
    get_company
)

from services.company_service import (
    create_employee,
    get_company_employees,
    get_assessment_count,
    get_completion_percentage
)

from services.knowledge_service import get_latest_document
from services.rag_service import index_pdf
from services.company_service import get_assessment_results
from services.company_service import get_employee_profile
from services.company_service import (
    get_employee_profile,
    get_employee_latest_assessment
)

from services.employee_service import get_employee

@company_bp.route("/company/dashboard")
def dashboard():

    if "company_id" not in session:
        return redirect("/company/login")

    employees = get_company_employees(
        session["company_id"]
    )

    documents = get_documents(
        session["company_id"]
    )

    assessment_count = get_assessment_count(
        session["company_id"]
    )

    completion_percentage = get_completion_percentage(
    session["company_id"]
)

    return render_template(
        "company/dashboard.html",
        company_name=session["company_name"],
        employee_count=len(employees),
        document_count=len(documents),
        assessment_count=assessment_count,
        completion_percentage=completion_percentage
    )

@company_bp.route(
    "/company/create-employee",
    methods=["POST"]
)
def create_employee_route():

    if "company_id" not in session:
        return jsonify({
            "success": False,
            "message": "Please login again."
        }), 401

    company_id = session["company_id"]

    full_name = request.form["full_name"].strip()
    email = request.form["email"].strip().lower()
    role = request.form["role"]

    if not full_name or not email or not role:

        return jsonify({
            "success": False,
            "message": "Please fill in all required fields."
        })

    password = create_employee(
        company_id,
        full_name,
        email,
        role
    )

    if password is None:

        return jsonify({
            "success": False,
            "message": "An employee with this email already exists."
        })

    return jsonify({
        "success": True,
        "email": email,
        "password": password
    })

@company_bp.route("/company/employees")
def employees():

    if "company_id" not in session:
        return redirect("/company/login")

    return render_template(
        "company/employees.html"
    )


@company_bp.route("/company/knowledge-base")
def knowledge_base():

    if "company_id" not in session:
        return redirect("/company/login")

    documents = get_documents(
        session["company_id"]
    )

    return render_template(
        "company/knowledge_base.html",
        documents=documents,
        company_name=session["company_name"]
    )


@company_bp.route("/company/assessments")
def assessments():

    if "company_id" not in session:
        return redirect("/company/login")

    results = get_assessment_results(
        session["company_id"]
    )

    return render_template(
        "company/assessments.html",
        company_name=session["company_name"],
        results=results
    )

@company_bp.route("/company/employees-data")
def employees_data():

    company_id = session["company_id"]

    employees = get_company_employees(
        company_id
    )

    return jsonify([
        {
            "id": e["id"],
            "name": e["full_name"],
            "email": e["email"],
            "role": e["role"],
            "status": e["status"]
        }
        for e in employees
    ])

@company_bp.route("/company/logout")
def company_logout():

    session.clear()

    flash(
        "Logged out successfully.",
        "success"
    )

    return redirect("/")

# -----------------------------------
# SETTINGS
# -----------------------------------

@company_bp.route("/company/settings")
def settings():

    if "company_id" not in session:
        return redirect("/company/login")

    company = get_company(
        session["company_id"]
    )

    employees = get_company_employees(
        session["company_id"]
    )

    return render_template(
        "company/settings.html",
        company=company,
        employee_count=len(employees)
    )


# -----------------------------------
# EMPLOYEE DETAILS
# -----------------------------------

@company_bp.route("/company/employee/<int:employee_id>")
def employee_detail(employee_id):

    if "company_id" not in session:
        return redirect("/company/login")

    employee = get_employee_profile(employee_id)

    # If employee hasn't completed profile
    if not employee:

        basic_employee = get_employee(employee_id)

        return render_template(
            "company/profile_pending.html",
            employee=basic_employee
        )

    return render_template(
        "company/employee_detail.html",
        employee=employee
    )

@company_bp.route(
    "/company/assessment-report/<int:employee_id>"
)
def assessment_report(employee_id):

    if "company_id" not in session:
        return redirect("/company/login")

    result = get_employee_latest_assessment(
        employee_id
    )

    if not result:

        employee = get_employee(employee_id)

        return render_template(
        "company/assessment_pending.html",
        employee=employee
    )


    employee = get_employee_profile(
        employee_id
    )

    score = result["assessment"]["score"]

    if score >= 85:
       verdict = "Ready for Onboarding"
       color = "emerald"

    elif score >= 70:
       verdict = "Nearly Ready"
       color = "amber"

    else:
       verdict = "Needs More Preparation"
    color = "red"


    return render_template(

    "employee/result.html",

    assessment=result["assessment"],

    questions=result["questions"],

    verdict=verdict,

    color=color,

    strengths=result["assessment"]["strengths"],

    weaknesses=result["assessment"]["weaknesses"],

    suggestions=result["assessment"]["suggestions"],

    employee=employee,

    company_view=True

)

@company_bp.route(
    "/company/upload-document",
    methods=["POST"]
)
def upload_document_route():

    if "company_id" not in session:
        return redirect("/company/login")

    if "document" not in request.files:

        flash(
            "Please select a PDF document.",
            "error"
        )

        return redirect("/company/knowledge-base")

    file = request.files["document"]

    if file.filename == "":

        flash(
            "Please select a PDF document.",
            "error"
        )

        return redirect("/company/knowledge-base")

    if not file.filename.lower().endswith(".pdf"):

        flash(
            "Only PDF files can be uploaded to the Knowledge Base.",
            "error"
        )

        return redirect("/company/knowledge-base")

    uploaded = upload_document(
    session["company_id"],
    file
)

    if not uploaded:

       flash(
        "A document with this name already exists in the Knowledge Base.",
        "warning"
    )

       return redirect("/company/knowledge-base")

    document = get_latest_document(
    session["company_id"]
)

    index_pdf(document)

    flash(
    "Knowledge Base document uploaded successfully.",
    "success"
)

    return redirect("/company/knowledge-base")

@company_bp.route(
    "/company/delete-document/<int:document_id>"
)
def delete_document_route(document_id):

    if "company_id" not in session:
        return redirect("/company/login")

    delete_document(document_id)

    flash(
        "Document removed successfully.",
        "success"
    )

    return redirect("/company/knowledge-base")

# ------------------------------------
# UPDATE ORGANIZATION DETAILS
# ------------------------------------

@company_bp.route(
    "/company/update-profile",
    methods=["POST"]
)
def update_profile():

    if "company_id" not in session:
        return redirect("/company/login")

    company_name = request.form["company_name"]
    company_email = request.form["company_email"]
    company_domain = request.form["company_domain"]
    industry = request.form["industry"]

    update_company(
        session["company_id"],
        company_name,
        company_email,
        company_domain,
        industry
    )

    session["company_name"] = company_name
    session["company_email"] = company_email

    return redirect("/company/settings")


# ------------------------------------
# CHANGE PASSWORD
# ------------------------------------

@company_bp.route(
    "/company/change-password",
    methods=["POST"]
)
def company_change_password():

    if "company_id" not in session:
        return redirect("/company/login")

    current_password = request.form["current_password"]
    new_password = request.form["new_password"]
    confirm_password = request.form["confirm_password"]

    if new_password != confirm_password:

        flash(
            "New passwords do not match.",
            "error"
        )

        return redirect("/company/settings")

    success = change_company_password(
        session["company_id"],
        current_password,
        new_password
    )

    if not success:

        flash(
            "Current password is incorrect.",
            "error"
        )

        return redirect("/company/settings")

    flash(
        "Password updated successfully.",
        "success"
    )

    return redirect("/company/settings")

@company_bp.route(
    "/company/update-hr",
    methods=["POST"]
)
def update_hr():

    if "company_id" not in session:
        return redirect("/company/login")

    hr_name = request.form["hr_name"]
    hr_email = request.form["hr_email"]
    hr_phone = request.form["hr_phone"]

    update_company_hr(
        session["company_id"],
        hr_name,
        hr_email,
        hr_phone
    )

    return redirect("/company/settings")