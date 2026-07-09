from database.db import get_connection
from services.evaluation_ai_service import evaluate_answer
from services.report_ai_service import generate_report

def create_assessment(employee_id, questions):

    conn = get_connection()

    cursor = conn.cursor()

    cursor.execute(
        """
        INSERT INTO assessments(employee_id)
        VALUES(?)
        """,
        (employee_id,)
    )

    assessment_id = cursor.lastrowid

    for q in questions:

        cursor.execute(
            """
            INSERT INTO assessment_questions
            (
                assessment_id,
                question,
                answer
            )
            VALUES
            (?, ?, ?)
            """,
            (
                assessment_id,
                q["question"],
                q["answer"]
            )
        )

    conn.commit()
    conn.close()

def get_employee_assessment(employee_id):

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
        return []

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

    return questions

def save_answers(employee_id, answers):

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
        return

    for question_id, answer in answers.items():

        conn.execute(
            """
            UPDATE assessment_questions
            SET employee_answer=?
            WHERE
                id=?
            AND assessment_id=?
            """,
            (
                answer,
                question_id,
                assessment["id"]
            )
        )

    conn.commit()
    conn.close()

def evaluate_assessment(employee_id):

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
        return

    questions = conn.execute(
        """
        SELECT *
        FROM assessment_questions
        WHERE assessment_id=?
        """,
        (assessment["id"],)
    ).fetchall()

    total_score = 0

    for question in questions:

        result = evaluate_answer(

            question["question"],

            question["answer"],

            question["employee_answer"]

        )

        conn.execute(
            """
            UPDATE assessment_questions
            SET
                score=?,
                feedback=?
            WHERE id=?
            """,
            (
                result["score"],
                result["feedback"],
                question["id"]
            )
        )

        total_score += result["score"]

    percentage = round(
        (total_score / (len(questions) * 10)) * 100
    )
    
    report_input = []

    for question in questions:

      report_input.append({

        "question": question["question"],

        "expected_answer": question["answer"],

        "employee_answer": question["employee_answer"],

        "score": question["score"],

        "feedback": question["feedback"]

    })

    report = generate_report(report_input)

    conn.execute(
    """
    UPDATE assessments
    SET

        score=?,

        status='COMPLETED',

        completed_at=CURRENT_TIMESTAMP,

        strengths=?,

        weaknesses=?,

        suggestions=?

    WHERE id=?
    """,
    (

        percentage,

        "\n".join(report["strengths"]),

        "\n".join(report["weaknesses"]),

        "\n".join(report["suggestions"]),

        assessment["id"]

    )
)
 
    conn.execute(
    """
    UPDATE employees
    SET status='ONBOARDING_COMPLETED'
    WHERE id=?
    """,
    (employee_id,)
)

    conn.commit()
    conn.close()

def get_assessment_result(employee_id):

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