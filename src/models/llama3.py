import os

from dotenv import load_dotenv
from openai import OpenAI
from tenacity import (
    retry,
    stop_after_attempt,
    wait_random_exponential,
    retry_if_exception_type,
)

from src.utils.helpers import SYSTEM_PROMPT

load_dotenv()

# Together.ai model catalog changes over time - verify this ID is still
# live at together.ai/models before running the full pipeline.
#
# meta-llama/Meta-Llama-3-70B-Instruct-Turbo was retired to a
# dedicated-endpoint-only tier (confirmed 2026-09-29: pilot run failed
# with "Unable to access non-serverless model"). Switched to the
# serverless successor priced in the thesis's own cost-estimate fallback
# (Section 11): meta-llama/Llama-3.3-70B-Instruct-Turbo, $1.04/1M tokens.
MODEL_NAME = "meta-llama/Llama-3.3-70B-Instruct-Turbo"

TOGETHER_BASE_URL = "https://api.together.xyz/v1"

_client = None


def _get_client():
    global _client

    if _client is None:
        api_key = os.getenv("TOGETHER_API_KEY")

        if not api_key:
            raise RuntimeError(
                "TOGETHER_API_KEY is not set. Add it to your .env file "
                "(see .env.example)."
            )

        _client = OpenAI(api_key=api_key, base_url=TOGETHER_BASE_URL)

    return _client


@retry(
    wait=wait_random_exponential(min=2, max=60),
    stop=stop_after_attempt(6),
    retry=retry_if_exception_type(Exception),
    reraise=True,
)
def generate(prompt, system_prompt=SYSTEM_PROMPT, temperature=0.7, seed=None, max_tokens=300):
    """
    Call Llama 3.3 70B (via Together's OpenAI-compatible API) with a single
    user prompt. Mirrors src/models/gpt4o.py's signature so experiment
    scripts can treat both models interchangeably.
    """

    client = _get_client()

    kwargs = {
        "model": MODEL_NAME,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": prompt},
        ],
        "temperature": temperature,
        "max_tokens": max_tokens,
    }

    if seed is not None:
        kwargs["seed"] = seed

    response = client.chat.completions.create(**kwargs)

    return response.choices[0].message.content
