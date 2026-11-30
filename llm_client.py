"""Production-grade Gemini LLM client with multi-key support and automatic model fallback."""

import logging
import os
from dotenv import load_dotenv
from langchain_core.runnables import Runnable
from langchain_google_genai import ChatGoogleGenerativeAI
from pydantic import SecretStr

load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("PromptAutomationEngine")

FALLBACK_MODELS = [
    "gemini-2.5-flash",
    "gemini-2.5-flash-lite",
    "gemini-2.0-flash",
]


def resolve_api_key() -> SecretStr:
    """Safely resolve API key from standard environment variables."""
    key = (
        os.getenv("GOOGLE_API_KEY", "").strip()
        or os.getenv("GEMINI_API_KEY", "").strip()
    )
    if not key:
        raise EnvironmentError(
            "API key not found. Set GOOGLE_API_KEY or GEMINI_API_KEY in your environment."
        )
    return SecretStr(key)


def get_gemini_llm(temperature: float = 0.1) -> Runnable:
    """Create a ChatGoogleGenerativeAI runnable with built-in model fallbacks and retries."""
    secret_key = resolve_api_key()
    preferred_model = os.getenv("GEMINI_MODEL", FALLBACK_MODELS[0]).strip()

    ordered_models = [preferred_model] + [
        m for m in FALLBACK_MODELS if m != preferred_model
    ]

    primary_llm = ChatGoogleGenerativeAI(
        model=ordered_models[0],
        google_api_key=secret_key,
        temperature=temperature,
        max_retries=3,
        timeout=30,
    )

    fallback_llms = [
        ChatGoogleGenerativeAI(
            model=model_name,
            google_api_key=secret_key,
            temperature=temperature,
            max_retries=2,
            timeout=30,
        )
        for model_name in ordered_models[1:]
    ]

    return primary_llm.with_fallbacks(fallback_llms)