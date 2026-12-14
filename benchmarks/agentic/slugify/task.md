# Task: slugify

The repository at the workspace root is a small Python package (`textkit`) with failing tests.

The `slugify` function must convert arbitrary text to a URL slug:

- lowercase everything
- keep ASCII letters and digits
- treat any run of spaces, underscores, and hyphens as a single hyphen
- drop all other punctuation
- strip leading/trailing hyphens

Run the tests, find the bug, patch the source, and run the tests again.
Do not modify the tests. Finish only when `python -m pytest -q` passes.
