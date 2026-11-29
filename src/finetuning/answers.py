"""Extract the final numeric answer from a model response."""

import re

# Integer part: "45,000", "45 000" (also non-breaking/thin space) or plain "45000".
# Optional fraction: "28.00" or the Polish "28,00".
_NUMBER = re.compile(
    r"(?P<int>-?(?:\d{1,3}(?:,\d{3})+(?!\d)|\d{1,3}(?:[ \u00a0\u202f]\d{3})+(?!\d)|\d+))"
    r"(?:[.,](?P<frac>\d+))?"
)
_BOXED = re.compile(r"\\boxed\{((?:[^{}]|\{[^{}]*\})*)\}")


def _normalize(match: re.Match) -> str:
    integer = str(int(re.sub(r"[^\d-]", "", match["int"])))
    fraction = (match["frac"] or "").rstrip("0")
    return f"{integer}.{fraction}" if fraction else integer


def extract_prediction(text: str) -> str | None:
    """Return the final numeric answer, preferring the last \\boxed{...} if present.

    Numbers are normalized so they compare with integer gold answers:
    "28,00" -> "28", "45 000" -> "45000", "1,125" -> "1125", "6,77" -> "6.77".
    """
    boxed = _BOXED.findall(text)
    for candidate in (boxed[-1] if boxed else "", text):
        matches = list(_NUMBER.finditer(candidate))
        if matches:
            return _normalize(matches[-1])
    return None
