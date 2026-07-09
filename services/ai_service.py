import os

print("Groq Key:", os.getenv("GROQ_API_KEY"))

from groq import Groq

MODEL_NAME = os.getenv(
    "GROQ_MODEL",
    "llama-3.3-70b-versatile"
)

client = Groq(
    api_key=os.getenv("GROQ_API_KEY")
)


def ask_llm(prompt):

    try:

        response = client.chat.completions.create(

            model=MODEL_NAME,

            messages=[
                {
                    "role": "user",
                    "content": prompt
                }
            ],

            temperature=0.3

        )

        return response.choices[0].message.content

    except Exception as e:

        print("AI ERROR:", e)

        return (
            "Sorry, NexusAI is currently unable to "
            "generate a response. Please try again later."
        )


# Backward compatibility
def generate_response(prompt):
    return ask_llm(prompt)