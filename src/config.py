"""Configuration and OpenAI-compatible client helpers for FIT-AI / LLM services."""

import os
from dotenv import load_dotenv
from openai import OpenAI

DEFAULT_BASE_URL = "https://api-fit.hcmus.edu.vn/v1"
DEFAULT_MODEL = "Qwen-27B"


def get_model_name() -> str:
    """Return the configured LLM model name."""
    load_dotenv()
    return os.getenv("FITAI_MODEL", DEFAULT_MODEL).strip() or DEFAULT_MODEL


def create_llm_client() -> OpenAI:
    """Create an OpenAI-compatible client using environment variables."""
    load_dotenv()
    api_key = os.getenv("FITAI_API_KEY") or os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError(
            "Missing API key. Set FITAI_API_KEY (or OPENAI_API_KEY) in .env or environment."
        )
    base_url = os.getenv("FITAI_BASE_URL", DEFAULT_BASE_URL).strip() or DEFAULT_BASE_URL
    return OpenAI(
        base_url=base_url,
        api_key=api_key,
        timeout=30.0,
        max_retries=2,
        default_headers={"User-Agent": "TechNova-Helpdesk-Agent/1.0"},
    )
