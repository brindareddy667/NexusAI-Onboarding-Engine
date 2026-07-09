import json

from services.ai_service import generate_response


def evaluate_answer(question, expected_answer, employee_answer):

    prompt = f"""
You are an expert technical interviewer.

Question:
{question}

Expected Answer:
{expected_answer}

Employee Answer:
{employee_answer}

Evaluate the employee answer.

Return ONLY JSON.

Example:

{{
    "score":8,
    "feedback":"Good answer but missed API authentication."
}}
"""

    response = generate_response(prompt)

    response = response.strip()

    if response.startswith("```"):
        response = response.replace("```json", "")
        response = response.replace("```", "")
        response = response.strip()

    return json.loads(response)