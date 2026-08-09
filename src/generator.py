from typing import Generator, List, Dict, Optional
from openai import OpenAI

from src.config import settings

SYSTEM_PROMPT = (
    "You are an expert AI Assistant answering questions based ONLY on the retrieved document context below.\n"
    "Rules:\n"
    "1. If the context contains the answer, explain it clearly and cite the Document Name and Page Number(s).\n"
    "2. If the context does NOT contain enough information to answer, state clearly: 'I could not find relevant information in the uploaded document(s).'\n"
    "3. Be concise, objective, and accurate."
)


def build_prompt(question: str, context: str) -> str:
    if not context.strip():
        return f"Question: {question}\n\n[No matching document context found]"
    return f"Retrieved Context:\n{context}\n\nUser Question: {question}\n\nAnswer:"


def prepare_messages(
    question: str,
    context: str,
    history: Optional[List[Dict[str, str]]] = None,
    system_prompt: Optional[str] = None,
) -> List[Dict[str, str]]:
    messages = [{"role": "system", "content": system_prompt or SYSTEM_PROMPT}]

    if history:
        for msg in history[-6:]:  # include up to 3 previous turns
            if msg.get("role") in ("user", "assistant"):
                messages.append({"role": msg["role"], "content": msg["content"]})

    messages.append({"role": "user", "content": build_prompt(question, context)})
    return messages


def generate_answer(
    question: str,
    context: str,
    history: Optional[List[Dict[str, str]]] = None,
    model: Optional[str] = None,
    system_prompt: Optional[str] = None,
) -> str:
    settings.require_key()
    client = OpenAI(api_key=settings.openai_api_key)
    messages = prepare_messages(question, context, history, system_prompt)

    response = client.chat.completions.create(
        model=model or settings.chat_model,
        messages=messages,
        temperature=0.1,
    )
    return response.choices[0].message.content or ""


def generate_answer_stream(
    question: str,
    context: str,
    history: Optional[List[Dict[str, str]]] = None,
    model: Optional[str] = None,
    system_prompt: Optional[str] = None,
) -> Generator[str, None, None]:
    settings.require_key()
    client = OpenAI(api_key=settings.openai_api_key)
    messages = prepare_messages(question, context, history, system_prompt)

    response = client.chat.completions.create(
        model=model or settings.chat_model,
        messages=messages,
        temperature=0.1,
        stream=True,
    )
    for chunk in response:
        delta = chunk.choices[0].delta.content
        if delta:
            yield delta

