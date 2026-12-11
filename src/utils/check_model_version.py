"""
Prints which exact model snapshot the alias used in src/models/gpt4o.py
currently points to, by reading the model name the API reports in its reply.

One call, 5 output tokens: costs a fraction of a cent.

Usage: python -m src.utils.check_model_version
Needs OPENAI_API_KEY in .env (same as the experiments).
"""

from src.models import gpt4o


def main():
    client = gpt4o._get_client()

    response = client.chat.completions.create(
        model=gpt4o.MODEL_NAME,
        messages=[{"role": "user", "content": "Reply with the single word: ok"}],
        max_tokens=5,
        temperature=0,
    )

    print(f"Alias requested   : {gpt4o.MODEL_NAME}")
    print(f"Snapshot answering: {response.model}")
    print(f"System fingerprint: {getattr(response, 'system_fingerprint', None)}")
    print("\nWrite the snapshot name and today's date into the thesis, and use it as")
    print("MODEL_NAME for RQ2 so later runs stay on a fixed version.")


if __name__ == "__main__":
    main()
