from dotenv import load_dotenv

load_dotenv()

from flask import Flask
from database.db import init_db
from routes.auth_routes import auth_bp
from routes.company_routes import company_bp
from flask import render_template
from routes.employee_routes import employee_bp
import os
from flask import send_from_directory



app = Flask(__name__)

app.secret_key = os.getenv("SECRET_KEY")

app.register_blueprint(auth_bp)
app.register_blueprint(company_bp)
app.register_blueprint(employee_bp)

@app.route("/")
def home():
    return render_template(
        "public/home.html"
    )

@app.route("/uploads/<path:filename>")
def uploaded_file(filename):

    return send_from_directory(
        "uploads",
        filename
    )


init_db()

if __name__ == "__main__":

    port = int(os.environ.get("PORT", 5000))

    app.run(
        host="0.0.0.0",
        port=port,
        debug=False
    )