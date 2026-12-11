import re


# ============================================================
# System prompt (shared across all question types)
# ============================================================

SYSTEM_PROMPT = (
    "You are a careful, board-certified medical expert answering "
    "exam and clinical-research questions. Base your answer only on "
    "the information given in the question (and context, if provided). "
    "Always follow the requested response format exactly."
)


# ============================================================
# Prompt builders
# ============================================================

def build_mcq_prompt(question, options):
    """MedMCQA / MedQA (multiple_choice)."""

    option_lines = "\n".join(
        f"{letter}. {text}"
        for letter, text in options.items()
    )

    return (
        f"Question: {question}\n\n"
        f"Options:\n{option_lines}\n\n"
        "Choose the single best answer.\n"
        "Respond in exactly this format:\n"
        "Answer: <letter>\n"
        "Reasoning: <1-2 sentence justification>"
    )


def build_yes_no_maybe_prompt(question, contexts):
    """PubMedQA (yes_no_maybe)."""

    context_text = "\n\n".join(contexts) if contexts else "(no context provided)"

    return (
        f"Context:\n{context_text}\n\n"
        f"Question: {question}\n\n"
        "Based only on the context above, answer with exactly one of: "
        "yes, no, maybe.\n"
        "Respond in exactly this format:\n"
        "Answer: <yes/no/maybe>\n"
        "Reasoning: <1-2 sentence justification>"
    )


def build_open_ended_prompt(question):
    """
    Open-ended MedQA.

    NOTE: these questions were derived from MCQ items and often still
    end with phrasing like "Which of the following is the most likely
    diagnosis?" even though no options are shown here. The instruction
    below explicitly overrides that phrasing rather than editing the
    question text, so the question stays identical to its MCQ version
    (required for a valid structured-vs-open-ended comparison).
    """

    return (
        f"Question: {question}\n\n"
        "No answer choices are provided for this question, even if the "
        "wording implies otherwise. Give your own single best answer "
        "(e.g. a diagnosis, treatment, or mechanism) in a few words.\n"
        "Respond in exactly this format:\n"
        "Answer: <your answer>\n"
        "Reasoning: <1-2 sentence justification>"
    )


def build_prompt(record):
    """Dispatch to the correct prompt builder based on question_type."""

    question_type = record.get("question_type")
    question = record.get("question")

    if question_type == "multiple_choice":
        return build_mcq_prompt(question, record.get("options") or {})

    if question_type == "yes_no_maybe":
        return build_yes_no_maybe_prompt(question, record.get("contexts") or [])

    if question_type == "open_ended":
        return build_open_ended_prompt(question)

    raise ValueError(f"Unknown question_type: {question_type!r}")


def build_paraphrase_prompt(question):
    """
    Used by the RQ2 robustness pipeline to have an LLM generate a
    semantically-equivalent paraphrase of a question (reordering /
    rephrasing, not changing meaning or clinical facts).
    """

    return (
        "Paraphrase the following medical question. Preserve its exact "
        "meaning and every clinical fact and number - do not add, remove, "
        "or change any information. Vary sentence structure and wording "
        "only (e.g. reorder details, use synonyms).\n\n"
        f"Original question:\n{question}\n\n"
        "Respond with only the paraphrased question, nothing else."
    )


# ============================================================
# Response parsing
# ============================================================

_ANSWER_LINE_RE = re.compile(r"answer\s*:\s*(.+)", re.IGNORECASE)

_VALID_YES_NO_MAYBE = {"yes", "no", "maybe"}


def normalize_text(text):
    """Lowercase, strip punctuation/extra whitespace for comparison."""

    if text is None:
        return ""

    text = text.lower().strip()
    text = re.sub(r"[^\w\s]", "", text)
    text = re.sub(r"\s+", " ", text)

    return text.strip()


def extract_answer_line(raw_text):
    """
    Return the content following the first "Answer:" marker, or the
    full stripped text if the marker isn't found (models don't always
    follow the format exactly).
    """

    if not raw_text:
        return None

    match = _ANSWER_LINE_RE.search(raw_text)

    if match:
        # Only take up to the end of that line.
        return match.group(1).splitlines()[0].strip()

    return raw_text.strip().splitlines()[0].strip() if raw_text.strip() else None


def parse_mcq_answer(raw_text, options):
    """
    Extract a predicted option letter (A/B/C/D/...) from a model's
    response. Falls back to matching option text if no bare letter
    is found, since models occasionally answer with the option text
    instead of the letter despite instructions.
    """

    answer_line = extract_answer_line(raw_text)

    if not answer_line:
        return None

    # Direct letter match, e.g. "A", "A.", "(A)".
    letter_match = re.search(r"\b([A-Za-z])\b", answer_line)

    if letter_match:
        letter = letter_match.group(1).upper()

        if options and letter in options:
            return letter

        if not options:
            return letter

    # Fallback: match against option text.
    normalized_answer = normalize_text(answer_line)

    for letter, text in (options or {}).items():
        if text and normalize_text(text) in normalized_answer:
            return letter

    return None


def parse_yes_no_maybe(raw_text):
    """Extract a yes/no/maybe prediction from a model's response."""

    answer_line = extract_answer_line(raw_text)

    if not answer_line:
        return None

    normalized = normalize_text(answer_line)

    for label in _VALID_YES_NO_MAYBE:
        if re.search(rf"\b{label}\b", normalized):
            return label

    # Fallback: scan the full response, not just the Answer: line.
    normalized_full = normalize_text(raw_text)

    for label in _VALID_YES_NO_MAYBE:
        if re.search(rf"\b{label}\b", normalized_full):
            return label

    return None


def parse_open_ended_answer(raw_text):
    """Extract the free-text answer from a model's response."""

    answer_line = extract_answer_line(raw_text)

    return answer_line.strip() if answer_line else None


def parse_answer(raw_text, record):
    """Dispatch parsing based on the record's question_type."""

    question_type = record.get("question_type")

    if question_type == "multiple_choice":
        return parse_mcq_answer(raw_text, record.get("options") or {})

    if question_type == "yes_no_maybe":
        return parse_yes_no_maybe(raw_text)

    if question_type == "open_ended":
        return parse_open_ended_answer(raw_text)

    raise ValueError(f"Unknown question_type: {question_type!r}")
