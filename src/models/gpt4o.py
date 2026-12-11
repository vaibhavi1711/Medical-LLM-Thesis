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

# Pinned to a dated snapshot so later runs (RQ2 and any reruns) cannot silently
# change model. The RQ1 baseline (29 Sep 2026) was run with the alias "gpt-4o";
# the OpenAI usage dashboard bills all 12,000 of those requests to this same
# snapshot, and the alias resolved to it again on 13 Oct 2026
# (python -m src.utils.check_model_version).
MODEL_NAME = "gpt-4o-2024-08-06"

_client = None


def _get_client():
    global _client

    if _client is None:
        api_key = os.getenv("OPENAI_API_KEY")

        if not api_key:
            raise RuntimeError(
                "OPENAI_API_KEY is not set. Add it to your .env file "
                "(see .env.example)."
            )

        _client = OpenAI(api_key=api_key)

    return _client


@retry(
    wait=wait_random_exponential(min=2, max=60),
    stop=stop_after_attempt(6),
    retry=retry_if_exception_type(Exception),
    reraise=True,
)
def generate(prompt, system_prompt=SYSTEM_PROMPT, temperature=0.7, seed=None, max_tokens=300):
    """
    Call GPT-4o with a single user prompt.

    temperature: kept > 0 (default 0.7) on purpose - at temperature 0
    the 3 repeated runs used for the consistency metric would collapse
    to near-identical outputs, defeating the point of measuring
    consistency. `seed` makes each individual run reproducible even
    though temperature is non-zero.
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
