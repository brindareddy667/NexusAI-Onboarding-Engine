from flask import (
    Blueprint,
    render_template,
    request,
    redirect,
    session,
    flash
)

from services.employee_service import (
    login_employee,
    change_employee_password,
    get_employee,
    upload_resume,
    update_employee
)

import os

from werkzeug.utils import secure_filename

from services.company_service import get_company_documents

from services.knowledge_service import get_documents
from services.roadmap_service import (
    get_employee_roadmap,
    calculate_progress
)

from services.roadmap_service import complete_task
from services.employee_service import get_employee

from flask import jsonify

from services.summary_service import summarize_document

from services.knowledge_service import get_document_by_id


from services.resume_service import extract_resume_text

from services.roadmap_ai_service import generate_roadmap

from services.roadmap_service import save_roadmap

from services.chat_service import ask_company_chat

from services.roadmap_service import roadmap_completed

from services.assessment_ai_service import generate_assessment
from services.assessment_service import (
    create_assessment,
    get_employee_assessment
)

from services.assessment_service import (
    create_assessment,
    get_employee_assessment,
    save_answers
)

from services.assessment_service import (
    get_assessment_result
)

from services.assessment_service import evaluate_assessment
from services.profile_service import profile_completed
from services.profile_service import save_profile
from services.auth_service import get_company

employee_bp = Blueprint(
    "employee",
    __name__
)


# -------------------------------
# Employee Login Page
# -------------------------------

@employee_bp.route("/employee/login")
def employee_login_page():

    return render_template(
        "public/employee_login.html"
    )


# -------------------------------
# Employee Login
# -------------------------------

@employee_bp.route(
    "/employee/login",
    methods=["POST"]
)
def employee_login():

    email = request.form["email"].strip().lower()
    password = request.form["password"]

    if not email or not password:

        flash(
            "Please enter both email and password.",
            "error"
        )

        return redirect("/employee/login")

    employee = login_employee(
        email,
        password
    )

    if not employee:

        flash(
            "Invalid email or password.",
            "error"
        )

        return redirect("/employee/login")

    session["employee_id"] = employee["id"]
    session["employee_name"] = employee["full_name"]

    if employee["first_login"] == 1:

        return redirect(
            "/employee/change-password"
        )

    flash(
        f"Welcome back, {employee['full_name']}!",
        "success"
    )

    return redirect(
        "/employee/dashboard"
    )


# -------------------------------
# Change Password Page
# -------------------------------

@employee_bp.route(
    "/employee/change-password"
)
def change_password_page():

    if "employee_id" not in session:

        return redirect(
            "/employee/login"
        )

    return render_template(
        "employee/change_password.html"
    )


# -------------------------------
# Update Password
# -------------------------------

@employee_bp.route(
    "/employee/change-password",
    methods=["POST"]
)
def update_password():

    new_password = request.form[
        "password"
    ]

    change_employee_password(
        session["employee_id"],
        new_password
    )

    flash(
        "Password updated successfully.",
        "success"
    )

    if profile_completed(session["employee_id"]):

      return redirect(
        "/employee/dashboard"
    )

    return redirect(
    "/employee/profile-form"
)


# -------------------------------
# Employee Dashboard
# -------------------------------

@employee_bp.route("/employee/dashboard")
def employee_dashboard():

    if "employee_id" not in session:
        return redirect("/employee/login")

    employee = get_employee(
        session["employee_id"]
    )

    company = get_company(
        employee["company_id"]
    )

    return render_template(
        "employee/dashboard.html",
        employee=employee,
        company=company
    )

@employee_bp.route(
    "/employee/upload-resume",
    methods=["POST"]
)
def upload_resume_route():

    if "employee_id" not in session:
        return redirect("/employee/login")

    file = request.files.get("resume")

    if not file or file.filename == "":

        flash(
            "Please select a resume to upload.",
            "error"
        )

        return redirect("/employee/dashboard")

    if not file.filename.lower().endswith(".pdf"):

        flash(
            "Only PDF resumes are allowed.",
            "error"
        )

        return redirect("/employee/dashboard")

    filename = f"{session['employee_id']}_{secure_filename(file.filename)}"

    os.makedirs(
        os.path.join("uploads", "resumes"),
        exist_ok=True
    )

    save_path = os.path.join(
        "uploads",
        "resumes",
        filename
    )

    file.save(save_path)

    upload_resume(
        session["employee_id"],
        save_path
    )


    flash(
        "Resume uploaded successfully.",
        "success"
    )

    return redirect(
        "/employee/generating-roadmap"
    )

@employee_bp.route("/employee/generating-roadmap")
def generating_roadmap():

    if "employee_id" not in session:
        return redirect("/employee/login")

    return render_template(

        "employee/loading.html",

        title="Generating Your AI Roadmap",

        message="NexusAI is creating a personalized onboarding journey based on your resume and role.",

        steps=[

            "Reading your resume",

            "Analyzing your technical skills",

            "Understanding your job role",

            "Designing a personalized learning roadmap"

        ],

        redirect_script="""
setTimeout(async ()=>{

    await fetch('/employee/generate-roadmap',{
        method:'POST'
    });

    window.location='/employee/roadmap';

},1000);
"""

    )


@employee_bp.route(
    "/employee/generate-roadmap",
    methods=["POST"]
)
def generate_employee_roadmap():

    if "employee_id" not in session:
        return "",401

    employee = get_employee(
    session["employee_id"]
)

    resume_path = employee["resume_path"]

    resume_text = extract_resume_text(
           resume_path
)

    roadmap = generate_roadmap(

        employee["role"],

        resume_text,

        ""

    )

    save_roadmap(

        employee["id"],

        roadmap

    )


    return "",204

    

@employee_bp.route("/employee/logout")
def employee_logout():

    session.clear()

    flash(
        "Logged out successfully.",
        "success"
    )

    return redirect("/")

@employee_bp.route("/employee/roadmap")
def roadmap():

    if "employee_id" not in session:
        return redirect("/employee/login")

    employee = get_employee(
    session["employee_id"]
)

    documents = get_documents(
        employee["company_id"]
    )

    roadmap = get_employee_roadmap(
        employee["id"]
    )

    progress = calculate_progress(
        employee["id"]
    )

    return render_template(
        "employee/roadmap.html",
        employee=employee,
        documents=documents,
        roadmap=roadmap,
        progress=progress
    )

@employee_bp.route("/employee/generating-assessment")
def generating_assessment():

    if "employee_id" not in session:
        return redirect("/employee/login")

    return render_template(

        "employee/loading.html",

        title="Preparing Your Assessment",

        message="NexusAI is creating a personalized assessment based on your role and company knowledge.",

        steps=[

            "Analyzing your role",

            "Reviewing company policies",

            "Creating technical questions",

            "Preparing assessment"

        ],

        redirect_script="""
setTimeout(async ()=>{

    await fetch('/employee/generate-assessment',{
        method:'POST'
    });

    window.location='/employee/assessment';

},1000);
"""
    )

@employee_bp.route(
    "/employee/generate-assessment",
    methods=["POST"]
)
def generate_employee_assessment():

    if "employee_id" not in session:
        return "",401

    employee = get_employee(
        session["employee_id"]
    )

    questions = generate_assessment(

        employee["role"],

        ""

    )

    create_assessment(

        employee["id"],

        questions

    )

    from database.db import get_connection

    conn = get_connection()

    conn.execute(
    """
    UPDATE employees
    SET status='ASSESSMENT_IN_PROGRESS'
    WHERE id=?
    """,
    (session["employee_id"],)
)

    conn.commit()
    conn.close()

    return "",204

@employee_bp.route("/employee/assessment")
def assessment():

    if "employee_id" not in session:
        return redirect("/employee/login")

    employee = get_employee(
        session["employee_id"]
    )

    if not roadmap_completed(
        employee["id"]
    ):

        flash(
            "Complete your roadmap before starting the assessment.",
            "error"
        )

        return redirect(
            "/employee/roadmap"
        )

    questions = get_employee_assessment(
    employee["id"]
)

    return render_template(

        "employee/assessment.html",

        employee=employee,

        questions=questions

    )


@employee_bp.route(
    "/employee/task/<int:task_id>/complete",
    methods=["POST"]
)
def complete_task_route(task_id):

    if "employee_id" not in session:
        return "", 401

    complete_task(task_id)

    return "", 204

@employee_bp.route("/employee/profile")
def employee_profile():

    if "employee_id" not in session:
        return redirect("/employee/login")

    employee = get_employee(
        session["employee_id"]
    )

    return render_template(
        "employee/profile.html",
        employee=employee
    )

@employee_bp.route(
    "/employee/update-profile",
    methods=["POST"]
)
def update_employee_profile():

    if "employee_id" not in session:
        return redirect("/employee/login")

    update_employee(
        session["employee_id"],
        request.form["full_name"],
        request.form["email"]
    )

    session["employee_name"] = request.form["full_name"]

    flash(
        "Profile updated successfully.",
        "success"
    )

    return redirect("/employee/profile")

@employee_bp.route(
    "/employee/profile/change-password",
    methods=["POST"]
)

def profile_change_password():

    if "employee_id" not in session:
        return redirect("/employee/login")

    new_password = request.form["new_password"]
    confirm_password = request.form["confirm_password"]

    if new_password != confirm_password:

        flash(
            "Passwords do not match.",
            "error"
        )

        return redirect("/employee/profile")

    change_employee_password(
        session["employee_id"],
        new_password
    )

    flash(
        "Password updated successfully.",
        "success"
    )

    return redirect("/employee/profile")

@employee_bp.route(
    "/employee/document-summary/<int:document_id>"
)
def document_summary(document_id):

    if "employee_id" not in session:

        return jsonify({
            "summary":"Unauthorized"
        }),401

    document = get_document_by_id(
        document_id
    )

    if not document:

        return jsonify({
            "summary":"Document not found."
        }),404

    summary = summarize_document(
        document_id
    )

    return jsonify({

        "summary":summary

    })

@employee_bp.route(
    "/employee/chat",
    methods=["POST"]
)
def employee_chat():

    if "employee_id" not in session:

        return jsonify({
            "answer": "Unauthorized"
        }), 401

    data = request.get_json()

    question = data.get(
        "message",
        ""
    )

    if question.strip() == "":

        return jsonify({
            "answer": "Please enter a question."
        })

    answer = ask_company_chat(
        question
    )

    return jsonify({

        "answer": answer

    })

@employee_bp.route(
    "/employee/submit-assessment",
    methods=["POST"]
)
def submit_assessment():

    if "employee_id" not in session:
        return redirect("/employee/login")

    answers = {}

    for key, value in request.form.items():

        if key.startswith("answer_"):

            question_id = int(
                key.replace("answer_", "")
            )

            answers[question_id] = value

    save_answers(

        session["employee_id"],

        answers

    )

    return redirect(
        "/employee/evaluating-assessment"
    )

@employee_bp.route(
    "/employee/evaluate-assessment",
    methods=["POST"]
)
def evaluate_employee_assessment():

    if "employee_id" not in session:
        return "", 401

    evaluate_assessment(
        session["employee_id"]
    )

    return "", 204

@employee_bp.route(
    "/employee/evaluating-assessment"
)
def evaluating_assessment():

    if "employee_id" not in session:
        return redirect("/employee/login")

    return render_template(

        "employee/loading.html",

        title="Evaluating Your Assessment",

        message="NexusAI is analyzing your responses and preparing your assessment report.",

        steps=[

            "Reviewing technical answers",

            "Evaluating problem solving",

            "Checking communication skills",

            "Preparing final report"

        ],

        redirect_script="""
setTimeout(async ()=>{

    await fetch('/employee/evaluate-assessment',{
        method:'POST'
    });

    window.location='/employee/result';

},1000);
"""

    )

@employee_bp.route("/employee/result")
def assessment_result():

    if "employee_id" not in session:
        return redirect("/employee/login")

    result = get_assessment_result(
        session["employee_id"]
    )

    if not result:
        return redirect("/employee/assessment")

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

        suggestions=result["assessment"]["suggestions"]

    )

@employee_bp.route("/employee/profile-form")
def employee_profile_form():

    if "employee_id" not in session:
        return redirect("/employee/login")

    if profile_completed(session["employee_id"]):
        return redirect("/employee/dashboard")

    employee = get_employee(session["employee_id"])

    return render_template(
        "employee/profile_form.html",
        employee=employee
    )

@employee_bp.route(
    "/employee/profile-form",
    methods=["POST"]
)
def save_employee_profile():

    if "employee_id" not in session:
        return redirect("/employee/login")

    data = {}

    data["employee_id"] = session["employee_id"]

    for key in request.form:

        data[key] = request.form[key]

    data["aadhaar_file"] = request.files["aadhaar_file"]
    data["pan_file"] = request.files["pan_file"]
    data["profile_photo"] = request.files["profile_photo"]

    save_profile(data)

    flash(
        "Employee profile completed successfully.",
        "success"
    )

    return redirect("/employee/dashboard")