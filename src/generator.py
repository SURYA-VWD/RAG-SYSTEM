from openai import OpenAI

from src.config import settings

SYSTEM_PROMPT = (
    "You answer questions using only the context provided. "
    "If the context does not contain the answer, say you could not find it in the document. "
    "Always cite the page numbers you used."
)


def build_prompt(question: str, context: str) -> str:
    return f"Context:\n{context}\n\nQuestion: {question}\n\nAnswer:"


def generate_answer(question: str, context: str) -> str:
    settings.require_key()
    client = OpenAI(api_key=settings.openai_api_key)
    response = client.chat.completions.create(
        model=settings.chat_model,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": build_prompt(question, context)},
        ],
        temperature=0.0,
    )
    return response.choices[0].message.content
