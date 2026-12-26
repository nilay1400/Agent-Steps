import pytest

from text_utils import normalize_text


@pytest.mark.parametrize("value, expected", [
    ("  Hello   WORLD  ", "hello world"),
    ("A\tB\nC", "a b c"),
    ("", ""),
    (" \t\n ", ""),
    ("  سلام   دنیا  ", "سلام دنیا"),
    (" CAFÉ ", "café"),
])
def test_normalization(value, expected):
    assert normalize_text(value) == expected


@pytest.mark.parametrize("value", [None, 42, ["hello"]])
def test_non_string(value):
    with pytest.raises(TypeError):
        normalize_text(value)
