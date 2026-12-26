# Coding agent report

Status: **passed**

## Request

Create text_utils.py with normalize_text(text: str) -> str.
Trim leading and trailing whitespace, collapse each internal run of whitespace
to one ordinary space, and lowercase the result using str.lower().
Support Unicode, including Persian. Empty and whitespace-only input returns "".
Raise TypeError for non-string input. Use the Python standard library.
Read the reference tests and run them before reporting completion.


## Changes

- text_utils.py

## Agent summary (model-generated)

Created `text_utils.py` with `normalize_text(text: str) -> str`.

- Trims surrounding whitespace and collapses internal whitespace to ordinary spaces.
- Uses `str.lower()` and supports Unicode, including Persian.
- Returns `""` for empty or whitespace-only input.
- Raises `TypeError` for non-string input.
- Uses only Python built-ins.

Read the reference tests and ran them: **9 passed**.

## Independent verification

Exit code: 0

Steps: 5; tool calls: 5; reported tokens: 3906

Error: none

~~~text
.........                                                                [100%]
Reference checks: 9 passed; 0 skipped/xfail (must be zero).

9 passed in 0.04s

~~~
