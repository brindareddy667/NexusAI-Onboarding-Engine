from flask import (
    Blueprint,
    render_template,
    request,
    redirect,
    session,
    flash
)

from services.auth_service import (
    create_company,
    login_company
)

auth_bp = Blueprint(
    "auth",
    __name__
)


@auth_bp.route("/company/register")
def company_register_page():
    return render_template(
        "public/company_register.html"
    )


@auth_bp.route(
    "/company/register",
    methods=["POST"]
)
def company_register():

    company_name = request.form["company_name"].strip()
    company_email = request.form["company_email"].strip().lower()
    company_domain = request.form["company_domain"].strip()
    industry = request.form["industry"]

    hr_name = request.form["hr_name"].strip()
    hr_email = request.form["hr_email"].strip().lower()
    hr_phone = request.form["hr_phone"].strip()

    password = request.form["password"]
    confirm_password = request.form["confirm_password"]

    if not all([
        company_name,
        company_email,
        company_domain,
        industry,
        hr_name,
        hr_email,
        hr_phone,
        password,
        confirm_password
    ]):

        flash(
            "Please fill in all required fields.",
            "error"
        )

        return redirect("/company/register")

    if password != confirm_password:

        flash(
            "Passwords do not match.",
            "error"
        )

        return redirect("/company/register")

    created = create_company(
        company_name,
        company_email,
        company_domain,
        industry,
        hr_name,
        hr_email,
        hr_phone,
        password
    )

    if not created:

        flash(
            "An organization with this email already exists.",
            "warning"
        )

        return redirect("/company/register")

    flash(
        "Organization created successfully. You can now sign in.",
        "success"
    )

    return redirect("/company/login")


@auth_bp.route("/company/login")
def company_login_page():
    return render_template(
        "public/company_login.html"
    )


@auth_bp.route(
    "/company/login",
    methods=["POST"]
)
def company_login():

    email = request.form["email"].strip().lower()
    password = request.form["password"]

    if not email or not password:

        flash(
            "Please enter both email and password.",
            "error"
        )

        return redirect("/company/login")

    company = login_company(
        email,
        password
    )

    if not company:

        flash(
            "Invalid email or password.",
            "error"
        )

        return redirect("/company/login")

    session["company_id"] = company["id"]
    session["company_name"] = company["company_name"]
    session["company_email"] = company["company_email"]

    flash(
        "Successfully logged in.",
        "success"
    )

    return redirect("/company/dashboard")