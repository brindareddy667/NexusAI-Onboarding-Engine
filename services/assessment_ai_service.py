import json

from services.ai_service import generate_response


def generate_assessment(

    role,

    company_context

):

    prompt = f"""
You are an onboarding assessment expert.

Create a professional onboarding assessment.

Employee Role:
{role}

Company Knowledge:
{company_context}

Generate EXACTLY 10 questions.

The assessment should contain:

- Technical questions
- Problem solving
- Work scenarios
- Team collaboration
- Company policy questions
- Best practices
- Communication

Return ONLY valid JSON.

Example:

[
    {{
        "question":"Explain REST APIs.",
        "answer":"A REST API is..."
    }}
]

No markdown.

Only JSON.
"""

    response = generate_response(prompt)

    response = response.strip()

    if response.startswith("```"):
        response = response.replace("```json", "")
        response = response.replace("```", "")
        response = response.strip()

    return json.loads(response)