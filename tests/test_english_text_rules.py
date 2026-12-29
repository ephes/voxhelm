from __future__ import annotations

import pytest

from synthesis.english_text_rules import normalize_english_numbers


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("1,250 people", "1250 people"),
        ("10,000,000 users.", "10000000 users."),
        ("72.5 degrees", "72 point 5 degrees"),
        ("Python 3.14. Then", "Python 3 point 1 4. Then"),
        ("1,250.75 miles", "1250 point 7 5 miles"),
        ("1.5% and GPT-4.5", "1 point 5% and GPT-4 point 5"),
        ("$1,250, $3.50, $1.5 million", "$1250, $3.50, $1 point 5 million"),
        ("at 9.30 pm, 9.30 PM", "at 9.30 pm, 9.30 PM"),
        ("7.30 A.M. from 9.30 to 10.45 pm", "7.30 A.M. from 9.30 to 10.45 pm"),
        ("8.15-9.30am or 2.5 amps", "8.15-9.30am or 2 point 5 amps"),
        # Not one number.
        ("3.14.2, 192.168.1.100, 12.5.2026", "3.14.2, 192.168.1.100, 12.5.2026"),
        ("1,2,3 and 1,25", "1,2,3 and 1,25"),
        ("v3.14 at 18:30", "v3.14 at 18:30"),
        ("In 2026. Then", "In 2026. Then"),
    ],
)
def test_numbers_lose_their_separators(text: str, expected: str) -> None:
    assert normalize_english_numbers(text) == expected
