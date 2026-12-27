import os
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

LLM_BASE_URL= os.getenv("LLM_BASE_URL")
LLM_API_KEY=os.getenv("LLM_API_KEY")
LLM_MODEL=os.getenv("LLM_MODEL")

client = OpenAI(
    api_key=LLM_API_KEY,
    base_url=LLM_BASE_URL
)

def ask_llm(system: str, user: str, history: list[dict] | None = None) -> str:
    messages = [{"role": "system", "content": system}]

    for message in (history or [])[-8:]:
        if message.get("role") in ("user", "assistant") and isinstance(message.get("content"), str):
            messages.append({
                "role": message["role"],
                "content": message["content"][:2000],
            })

    messages.append({"role": "user", "content": user})

    response = client.chat.completions.create(
        model=LLM_MODEL,
        messages=messages,
        temperature=0.1,
    )

    return response.choices[0].message.content

