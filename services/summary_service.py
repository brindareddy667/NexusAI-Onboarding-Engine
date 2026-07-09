from services.rag_service import search_document
from services.ai_service import generate_response


def summarize_document(document_id):

    docs = search_document(

        document_id,

        "Summarize this document."

    )

    context = "\n\n".join(

        doc.page_content

        for doc in docs

    )

    prompt = f"""
You are NexusAI.

Summarize the following company document.

Context:

{context}

Provide a concise summary in bullet points.
"""

    return generate_response(prompt)