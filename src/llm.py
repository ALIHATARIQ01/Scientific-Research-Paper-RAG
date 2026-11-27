"""Single entry point for calling the LLM (Gemini, OpenAI, or local Ollama, chosen in .env)."""
import os
import time

import requests
from dotenv import load_dotenv

load_dotenv(override=True)

TRANSIENT_CODES = {429, 500, 503}


def _gemini_call(prompt: str, temperature: float, model: str) -> str:
    from google import genai
    from google.genai import types

    client = genai.Client(api_key=os.environ["GEMINI_API_KEY"].strip())
    response = client.models.generate_content(
        model=model,
        contents=prompt,
        config=types.GenerateContentConfig(temperature=temperature),
    )
    return response.text or ""


def _ollama_call(prompt: str, temperature: float, model: str) -> str:
    host = os.getenv("OLLAMA_HOST", "http://localhost:11434").rstrip("/")
    try:
        response = requests.post(
            f"{host}/api/chat",
            json={
                "model": model,
                "messages": [{"role": "user", "content": prompt}],
                "stream": False,
                # Ollama's default context is small; 8192 fits 6+ chunks and comparison prompts
                "options": {"temperature": temperature, "num_ctx": 8192},
            },
            timeout=600,
        )
    except requests.ConnectionError as exc:
        raise RuntimeError("Ollama is not running. Start it with: ollama serve") from exc
    response.raise_for_status()
    return response.json()["message"]["content"]


def generate(prompt: str, temperature: float = 0.2, retries: int = 4) -> str:
    provider = os.getenv("LLM_PROVIDER", "gemini").lower()

    if provider == "ollama":
        model = os.getenv("LLM_MODEL") or "llama3.2:3b"
        return _ollama_call(prompt, temperature, model)

    if provider == "gemini":
        model = os.getenv("LLM_MODEL") or "gemini-3.8-flash"
        for attempt in range(retries):
            try:
                return _gemini_call(prompt, temperature, model)
            except Exception as exc:
                code = getattr(exc, "code", None)
                transient = code in TRANSIENT_CODES or "UNAVAILABLE" in str(exc)
                if not transient or attempt == retries - 1:
                    raise
                wait = 2 ** attempt * 3
                print(f"Gemini busy (attempt {attempt + 1}/{retries}); retrying in {wait}s")
                time.sleep(wait)

    if provider == "openai":
        from openai import OpenAI

        model = os.getenv("LLM_MODEL") or "gpt-4o-mini"
        client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
        response = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            temperature=temperature,
        )
        return response.choices[0].message.content or ""

    raise ValueError(f"Unknown LLM_PROVIDER '{provider}'. Use 'ollama', 'gemini', or 'openai'.")