from services.ai_service import generate_response
import json


def generate_report(questions):

    prompt = prompt = f"""
You are an HR onboarding evaluator.

Analyze the employee assessment below.

Assessment:
{questions}

Generate:

- 3 concise strengths
- 3 concise weaknesses
- 3 practical suggestions

Keep every point under 12 words.

Return ONLY valid JSON.

{{
    "strengths":[
        "...",
        "...",
        "..."
    ],
    "weaknesses":[
        "...",
        "...",
        "..."
    ],
    "suggestions":[
        "...",
        "...",
        "..."
    ]
}}
"""

    response = generate_response(prompt)

    response = response.strip()

    if response.startswith("```"):
        response = response.replace("```json", "")
        response = response.replace("```", "")
        response = response.strip()

    return json.loads(response)