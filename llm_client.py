import os, time, json
from dotenv import load_dotenv
from google import genai
from google.genai import types
from pydantic import BaseModel, ValidationError

load_dotenv()
MODEL = os.getenv("LLM_MODEL", "gemini-3.5-flash-lite")

def _call(system, prompt):
    client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
    resp = client.models.generate_content(
        model = MODEL, 
        contents = prompt,
        config = types.GenerateContentConfig(system_instruction=system)
    )
    if resp.usage_metadata is not None:
        tokens = resp.usage_metadata.total_token_count
    else:
        tokens = 0
    return resp.text, tokens

def ask(system: str, prompt: str, retries: int = 3) -> tuple[str, int]:
    for attempt in range(retries):
        try:
            return _call(system, prompt)
        except Exception as exc:
            if attempt == retries -1:
                raise
            wait = 2 ** attempt
            print(f"[retry {attempt+1}] {exc}; чекаю {wait}c")
            time.sleep(wait)

def ask_structured(system: str, prompt: str, schema, retries: int = 3) -> tuple[str, int]:
    for _ in range(retries):
        text, tokens = ask(system, prompt)
        text = text.strip().removeprefix("```json").removesuffix("```").strip()
        try:
            return schema.model_validate(json.loads(text))
        except (json.JSONDecodeError, ValidationError) as err:
            prompt += f"\n\nПопередня відповідь була невалідна: {err}. Виправ."
    raise ValueError("Модель не повернула валідний JSON")

if __name__ == "__main__":
    class Greeting(BaseModel):
        message: str

