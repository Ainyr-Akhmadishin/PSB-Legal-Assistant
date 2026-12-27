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

def ask_llm(system: str, user: str) -> str:
    response = client.chat.completions.create(
        model = LLM_MODEL,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        temperature=0.1,
    )

    return response.choices[0].message.content

