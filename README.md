# 🚀 NexusAI – AI-Powered Employee Onboarding Platform

NexusAI is an intelligent onboarding platform that automates employee onboarding using Artificial Intelligence, Retrieval-Augmented Generation (RAG), and Large Language Models (LLMs).

Instead of static onboarding documents, NexusAI creates personalized learning roadmaps based on an employee's role, resume, and the organization's knowledge base, while also evaluating onboarding progress through AI-generated assessments.

---

## ✨ Features

### 👨‍💼 Company Portal

- Company Registration & Login
- Employee Management
- Knowledge Base Management
- AI Assessment Monitoring
- Employee Progress Dashboard
- Company Settings

---

### 👤 Employee Portal

- Secure Login
- First-Time Password Change
- Complete Employee Profile
- Resume Upload
- AI Personalized Roadmap
- Task Tracking
- Evidence Submission
- AI Assessment
- Performance Report
- Completion Certificate

---

### 🤖 AI Features

- Resume-based onboarding personalization
- RAG-powered document retrieval
- AI-generated onboarding roadmap
- AI-generated assessments
- AI evaluation of answers
- AI-generated onboarding report

---

## 🧠 Tech Stack

### Frontend

- HTML5
- CSS3
- Tailwind CSS
- JavaScript

### Backend

- Python
- Flask

### AI

- Groq LLM
- LangChain
- Sentence Transformers
- ChromaDB
- RAG

### Database

- SQLite

### Other Libraries

- PyMuPDF
- python-docx
- Werkzeug

---

# 📋 System Workflow

1. Company registers.
2. Company uploads onboarding documents.
3. Documents are indexed into the vector database.
4. HR creates employee accounts.
5. Employee logs in.
6. Employee completes profile.
7. Employee uploads resume.
8. AI generates a personalized onboarding roadmap.
9. Employee completes onboarding tasks.
10. AI generates an assessment.
11. Employee answers assessment.
12. Groq AI evaluates responses.
13. Company reviews onboarding report.

---

# ⚙️ Installation

Clone the repository

```bash
git clone https://github.com/brindareddy667/NexusAI-Onboarding-Engine.git
```

Navigate into the project

```bash
cd NexusAI-Onboarding-Engine
```

Create a virtual environment

```bash
python -m venv venv
```

Activate it

Windows

```bash
venv\Scripts\activate
```

macOS/Linux

```bash
source venv/bin/activate
```

Install dependencies

```bash
pip install -r requirements.txt
```

Create a `.env` file

```env
SECRET_KEY=YOUR_SECRET_KEY
GROQ_API_KEY=YOUR_GROQ_API_KEY
GROQ_MODEL=llama-3.3-70b-versatile
DATABASE_PATH=database/nexus.db
UPLOAD_FOLDER=uploads
CHROMA_PATH=vector_store
```

Run the application

```bash
python app.py
```

---

# 📈 Future Enhancements

- Multi-reference onboarding tasks
- Automatic Knowledge Base mapping
- Missing document recommendations
- AI-based task verification
- GitHub repository validation
- Screenshot verification
- Dynamic roadmap generation
- AI mentor chatbot
- Manager approval workflow
- Analytics dashboard
- PostgreSQL support
- Cloud storage integration

