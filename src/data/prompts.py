"""Instruction prompt construction for OpenMIC instrument recognition."""

from __future__ import annotations

AUDIO_TAG = "<|audio|>"

_INSTRUCTION_TEMPLATE = (
    "Listen to the following audio clip and identify which musical instruments "
    "are present.\n\n"
    "Audio: {audio_tag}\n\n"
    "Choose only from this list of instruments: {instruments}.\n\n"
    "Respond with a comma-separated list of the instrument names you hear, "
    'using exactly the spellings from the list. '
    'If none of the listed instruments are clearly present, respond with "none".'
)


def build_instruction(class_list: list[str], audio_tag: str = AUDIO_TAG) -> str:
    return _INSTRUCTION_TEMPLATE.format(
        instruments=", ".join(class_list),
        audio_tag=audio_tag,
    )


def build_response(positives: list[str]) -> str:
    if not positives:
        return "none"
    return ", ".join(positives)


def parse_response(text: str, class_list: list[str]) -> list[str]:
    """Inverse of build_response: extract instruments from generated text.

    Robust to capitalization, semicolons, extra punctuation. Unknown tokens
    are silently dropped.
    """
    text = text.strip().lower()
    if not text or text == "none":
        return []
    valid = {c.lower(): c for c in class_list}
    found: list[str] = []
    for tok in text.replace(";", ",").replace("\n", ",").split(","):
        t = tok.strip().strip(".\"'` ").strip()
        if t in valid and valid[t] not in found:
            found.append(valid[t])
    return found
