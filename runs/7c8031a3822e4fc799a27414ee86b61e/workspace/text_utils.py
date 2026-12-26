"""Utilities for normalizing Unicode text."""


def normalize_text(text: str) -> str:
    """Trim and collapse whitespace, then lowercase Unicode text.

    Raise TypeError if text is not a string.
    """
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    return " ".join(text.split()).lower()
