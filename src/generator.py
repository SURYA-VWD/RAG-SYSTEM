import logging
from typing import Generator, List, Dict, Optional
from openai import OpenAI

from src.config import settings

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = (
    "You are an expert AI Assistant answering questions based ONLY on the retrieved document context below.\n"
    "Rules:\n"
    "1. If the context contains the answer, explain it clearly and cite the Document Name and Page Number(s).\n"
    "2. If the context does NOT contain enough information to answer, state clearly: 'I could not find relevant information in the uploaded document(s).'\n"
    "3. Be concise, objective, and accurate."
)


def get_client() -> OpenAI:
    settings.require_key()
    kwargs = {"api_key": settings.openai_api_key}
    if settings.openai_base_url:
        kwargs["base_url"] = settings.openai_base_url
    return OpenAI(**kwargs)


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


def _smart_extract_answer(question: str, context: str, error_info: str = "") -> str:
    if not context.strip():
        return (
            "I could not find relevant information in the uploaded PDF document(s).\n\n"
            "*(Note: Open **Settings** ⚙️ to add your Google Gemini API key).* "
        )

    # Clean lines from retrieved context
    lines = [l.strip() for l in context.split("\n") if l.strip() and not l.startswith("[Document:")]
    q_words = [w.lower() for w in question.split() if len(w) > 2]
    
    matched_lines = []
    for line in lines:
        if any(w in line.lower() for w in q_words):
            matched_lines.append(line)

    res_parts = ["### 📄 Information Retrieved from Document:\n"]
    if matched_lines:
        for m in list(dict.fromkeys(matched_lines))[:4]:
            res_parts.append(f"- **{m}**")
        res_parts.append("\n**Retrieved Document Passages**:\n```\n" + context + "\n```")
    else:
        res_parts.append("```\n" + context + "\n```")

    if error_info:
        res_parts.append(f"\n\n*(Note: {error_info} — Get a free Gemini API key from [Google AI Studio](https://aistudio.google.com/app/apikey) and paste it in the left sidebar box to enable generative answers).*")
    
    return "\n".join(res_parts)


def generate_answer(
    question: str,
    context: str,
    history: Optional[List[Dict[str, str]]] = None,
    model: Optional[str] = None,
    system_prompt: Optional[str] = None,
) -> str:
    target_model = model or settings.chat_model
    try:
        client = get_client()
        messages = prepare_messages(question, context, history, system_prompt)
        response = client.chat.completions.create(
            model=target_model,
            messages=messages,
            temperature=0.1,
        )
        return response.choices[0].message.content or ""
    except Exception as e:
        logger.warning(f"LLM API error ({e}). Returning direct document extraction.")
        return _smart_extract_answer(question, context, f"LLM model '{target_model}' reached limit or required key")


def generate_answer_stream(
    question: str,
    context: str,
    history: Optional[List[Dict[str, str]]] = None,
    model: Optional[str] = None,
    system_prompt: Optional[str] = None,
) -> Generator[str, None, None]:
    target_model = model or settings.chat_model
    try:
        client = get_client()
        messages = prepare_messages(question, context, history, system_prompt)
        response = client.chat.completions.create(
            model=target_model,
            messages=messages,
            temperature=0.1,
            stream=True,
        )
        for chunk in response:
            delta = chunk.choices[0].delta.content
            if delta:
                yield delta
    except Exception as e:
        logger.warning(f"LLM API stream error ({e}). Returning direct document extraction.")
        yield _smart_extract_answer(question, context, f"LLM model '{target_model}' reached limit or required key")


