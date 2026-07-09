from services.ai_service import ask_llm
from services.rag_service import retrieve_chunks


def ask_company_chat(question):

    question_lower = question.lower().strip()

    # Greetings
    if question_lower in ["hi", "hello", "hey", "hii", "helo"]:
        return (
            "Hello! 👋 I'm NexusAI, your onboarding assistant. "
            "Ask me anything about your company's documents, policies, onboarding process, or technical guides."
        )

    if "who are you" in question_lower:
        return (
            "I'm NexusAI, your AI onboarding assistant. "
            "I answer questions using your company's uploaded knowledge base and help you throughout your onboarding journey."
        )

    if "what can you do" in question_lower:
        return (
            "I can:\n\n"
            "• Answer questions from company documents\n"
            "• Explain HR policies\n"
            "• Help with onboarding\n"
            "• Explain technical documentation\n"
            "• Guide you through your learning roadmap"
        )

    if question_lower in ["thanks", "thank you", "thankyou"]:
        return (
            "You're welcome! 😊 If you have more questions about your company documents, just ask."
        )

    chunks = retrieve_chunks(
        question,
        k=8
    )

    if not chunks:
        return (
            "I couldn't find any relevant information "
            "in your company's knowledge base."
        )

    context = "\n\n".join(chunks)

    prompt = prompt = f"""
You are NexusAI, an intelligent onboarding assistant.

Use ONLY the information provided in the company documents.

If the answer exists, explain it clearly in a friendly and professional way.

If the answer does not exist in the documents, reply exactly:

"I couldn't find that information in the uploaded company documents."

Company Documents:

{context}

Employee Question:

{question}

Answer:
"""

    return ask_llm(prompt)