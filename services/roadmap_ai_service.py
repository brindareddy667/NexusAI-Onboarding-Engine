import json

from services.ai_service import generate_response


def generate_roadmap(

    role,
    resume_text,
    company_context

):

    prompt = prompt = f"""
You are NexusAI, an expert AI Employee Onboarding Assistant.

Your task is to generate a realistic, practical and personalized onboarding roadmap.

Employee Role:
{role}

Employee Resume:
{resume_text}

Company Knowledge Base:
{company_context}

--------------------------------------------------

RULES

1. Generate EXACTLY 7 onboarding steps.

2. Personalize the roadmap using:
- Employee role
- Resume
- Company knowledge (if available)

3. If the employee is in a TECHNICAL role
(Developer, Software Engineer, AI Engineer, Data Analyst, Intern, etc.):

Generate a practical onboarding roadmap focused on becoming productive in a software company.

Examples of topics include:
- Understanding the role and expectations
- Setting up the development environment
- Learning the project tech stack
- Git & GitHub workflow
- Coding standards
- Understanding project architecture
- APIs and backend/frontend workflow
- Working with databases
- Understanding AI components (if applicable)
- Building the first small feature
- Team collaboration
- Final review

DO NOT generate generic HR onboarding steps.

--------------------------------------------------

4. If the employee role is HR:

Generate an HR-specific onboarding roadmap.

Examples:

- Organization overview
- HR policies
- Employee lifecycle
- Recruitment workflow
- HRMS / ATS usage
- Interview process
- Employee engagement
- Compliance
- Payroll basics
- First HR activity
- Final review

DO NOT include technical development tasks.

--------------------------------------------------

5. Every task should be detailed and actionable.

BAD example:

Install VS Code.

GOOD example:

Prepare your complete development environment by installing the required tools, configuring Git, verifying Python installation, setting up your IDE and ensuring everything is ready before contributing to the project.

--------------------------------------------------

6. References

Whenever useful, provide ONE high-quality learning resource that directly helps complete the task.

Use specific tutorial pages instead of generic homepages.

Examples:

VS Code Setup
https://code.visualstudio.com/docs/setup/setup-overview

Git Installation
https://git-scm.com/book/en/v2/Getting-Started-Installing-Git

GitHub Getting Started
https://docs.github.com/en/get-started

Python Tutorial
https://docs.python.org/3/tutorial/

Docker Installation
https://docs.docker.com/get-started/get-docker/

React Learn
https://react.dev/learn

FastAPI Tutorial
https://fastapi.tiangolo.com/tutorial/

PostgreSQL Tutorial
https://www.postgresql.org/docs/current/tutorial-start.html

Microsoft Learn
https://learn.microsoft.com/

Only provide ONE reference per task.

--------------------------------------------------

7. Company documents

Only use company documents when they are genuinely required.

Maximum TWO company-document references in the entire roadmap.

Examples:

Company Handbook
(Yet to be uploaded by organization)

Project Architecture Document
(Yet to be uploaded by organization)

Leave reference_url empty for these.

DO NOT invent fake internal documents.

--------------------------------------------------

8. Some tasks do not require references.

For example:

- Meeting with mentor
- Team introduction
- Final review
- Feedback discussion

For these:

reference_name = ""

reference_url = ""

--------------------------------------------------

9. upload_required

Only use upload_required=true when the employee must submit something.

Examples:

- GitHub Repository

- Assignment

- Mini Project

- Screenshot

- Report

Otherwise use false.

Maximum TWO upload tasks.

--------------------------------------------------

10. estimated_time

Provide realistic durations.

Examples:

30 minutes

1 hour

2 hours

Half Day

1 Day

--------------------------------------------------

Return ONLY valid JSON.

Return EXACTLY this format.

[
  {{
    "step_number":1,
    "title":"",
    "description":"",
    "estimated_time":"",
    "reference_name":"",
    "reference_url":"",
    "upload_required":false
  }}
]

Do NOT return markdown.

Do NOT explain anything.

Return ONLY JSON.
"""

    response = generate_response(prompt)

    print("\n========== RAW RESPONSE ==========\n")
    print(response)
    print("\n===============================\n")

    response = response.strip()

    if response.startswith("```"):
        response = response.replace("```json", "")
        response = response.replace("```", "")
        response = response.strip()

    return json.loads(response)