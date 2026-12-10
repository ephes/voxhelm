"""Dictation replacements: rule parsing, whole-word matching, the shipped rules."""

from __future__ import annotations

from pathlib import Path

import pytest
from django.conf import settings as django_settings

from transcriptions.replacements import (
    ReplacementRulesError,
    apply_to_result,
    compile_rules,
    load_replacements,
    parse_rules,
)
from transcriptions.service import TranscriptionResult, TranscriptionSegment, TranscriptionWord

EXAMPLE_RULES = Path(django_settings.BASE_DIR) / "config" / "dictation_replacements.example.txt"


def rules(source: str):
    return compile_rules(parse_rules(source))


def test_rules_parse_spellings_comments_and_blank_lines() -> None:
    parsed = parse_rules(
        "# comment\n\n  Merch Request ,  Merch-Request => Merge   Request  \nSoul=>Sol\n"
    )
    assert [(rule.originals, rule.replacement) for rule in parsed] == [
        (("Merch Request", "Merch-Request"), "Merge Request"),
        (("Soul",), "Sol"),
    ]


@pytest.mark.parametrize(
    ("source", "message"),
    [
        ("Soul Sol", "line 1: expected"),
        ("Soul => Sol => Sun", "line 1: expected"),
        ("Soul =>", "line 1: empty"),
        (" , Soul => Sol", "line 1: empty"),
        ("-Soul => Sol", "must start with a letter or digit"),
        ("Soul- => Sol", "must start with a letter or digit"),
        ("Soul => Sol\nSOUL => Sun", "line 2: 'SOUL' is already a spelling on line 1"),
    ],
)
def test_invalid_rules_name_the_line(source: str, message: str) -> None:
    with pytest.raises(ReplacementRulesError, match=message):
        parse_rules(source)


def test_matches_whole_words_only_never_inside_a_word() -> None:
    replacements = rules("Soul => Sol\nVoxel => Voxhelm\nmerchen => mergen")
    text = "Soulmusik, Soulful, Voxels, Voxelgrafik, Märchen und vermerchen bleiben."
    assert replacements.apply(text) == (text, 0)
    assert replacements.apply("Das ÜberSoul und Soulä bleiben.") == (
        "Das ÜberSoul und Soulä bleiben.",
        0,
    )
    assert replacements.apply("GPT-6 Soul, Soul-Review (Voxel). merchen!") == (
        "GPT-6 Sol, Sol-Review (Voxhelm). mergen!",
        4,
    )


def test_matching_ignores_case_and_whitespace_runs() -> None:
    replacements = rules("Cloud Code => Claude Code")
    assert replacements.apply("cloud  code und CLOUD\nCODE") == ("Claude Code und Claude Code", 2)


def test_longest_spelling_wins_at_the_same_place() -> None:
    replacements = rules("Open Cloud => OpenClaw\nOpen Cloud Server => Nextcloud")
    assert replacements.apply("Der Open Cloud Server und Open Cloud.") == (
        "Der Nextcloud und OpenClaw.",
        2,
    )


def test_a_lowercase_word_rule_keeps_a_leading_capital() -> None:
    replacements = rules("merchen => mergen\nE-Merge => emerge\nCaptain Cook => kptncook")
    assert replacements.apply("Merchen? Ja, merchen.") == ("Mergen? Ja, mergen.", 2)
    assert replacements.apply("E-Merge und Captain Cook") == ("emerge und kptncook", 2)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Ich nutze Voice Inc.", "Ich nutze VoiceInk."),
        ("Voice Inc. Das ist gut.", "VoiceInk. Das ist gut."),
        ("Voice Inc. ist gut.", "VoiceInk ist gut."),
        ("Voice Inc., oder?", "VoiceInk, oder?"),
        ("Voice Inc ist gut.", "VoiceInk ist gut."),
    ],
)
def test_a_spelling_with_a_period_gives_back_a_sentence_end(text: str, expected: str) -> None:
    replacements = rules("Voice Inc., Voice Inc => VoiceInk")
    assert replacements.apply(text) == (expected, 1)


def test_a_combining_mark_keeps_the_match_inside_the_word() -> None:
    replacements = rules("Cafe => Bar\nSoul => Sol")
    decomposed = "Cafe\u0301 noir und \u0301Soul"
    assert replacements.apply(decomposed) == (decomposed, 0)
    assert replacements.apply("Cafe noir") == ("Bar noir", 1)


def test_a_joiner_keeps_the_match_inside_the_word() -> None:
    replacements = rules("\u0645\u06cc => x")
    word = "\u0645\u06cc\u200c\u062e\u0648\u0627\u0647\u0645"
    assert replacements.apply(word) == (word, 0)


def test_a_shorter_spelling_still_matches_where_a_longer_one_ends_in_a_word() -> None:
    replacements = rules("Open => Start\nOpen Cafe => Shop")
    assert replacements.apply("Open Cafe\u0301") == ("Start Cafe\u0301", 1)


def test_case_variants_follow_the_matcher() -> None:
    assert rules("\u03a3 => Sigma").apply("\u03c3 \u03c2 \u03a3") == ("Sigma Sigma Sigma", 3)


def test_a_possessive_is_not_a_sentence_end() -> None:
    replacements = rules("Voice Inc. => VoiceInk")
    assert replacements.apply("Voice Inc.'s team") == ("VoiceInk's team", 1)
    assert replacements.apply("Voice Inc.\u2019s team") == ("VoiceInk\u2019s team", 1)
    assert replacements.apply("\u201eVoice Inc.\u201cN\u00e4chster") == (
        "\u201eVoiceInk.\u201cN\u00e4chster",
        1,
    )


def test_a_sentence_period_survives_closing_quotes() -> None:
    replacements = rules("Voice Inc. => VoiceInk")
    assert replacements.apply("\u201eIch nutze Voice Inc.\u201c") == (
        "\u201eIch nutze VoiceInk.\u201c",
        1,
    )
    assert replacements.apply("(Voice Inc.) ja") == ("(VoiceInk.) ja", 1)


def test_only_an_all_lowercase_rule_carries_a_capital() -> None:
    replacements = rules("iPhone => eBay\nmerchen => mergen")
    assert replacements.apply("IPHONE und iphone") == ("eBay und eBay", 2)
    assert replacements.apply("MERCHEN") == ("Mergen", 1)


def test_sharp_s_spellings_are_distinct_like_the_matcher_sees_them() -> None:
    replacements = rules("Straße, STRASSE => Weg")
    assert replacements.apply("Straße und STRASSE und strasse") == ("Weg und Weg und Weg", 3)


def test_an_identical_spelling_is_not_counted() -> None:
    replacements = rules("Sol => Sol")
    assert replacements.apply("GPT-6 Sol") == ("GPT-6 Sol", 0)


def test_no_rules_change_nothing() -> None:
    assert rules("# nothing yet\n").apply("Soul") == ("Soul", 0)


def test_apply_to_result_changes_text_and_segments_but_not_words() -> None:
    result = TranscriptionResult(
        text="Frag GPT-6 Soul. Dann Voxelm.",
        language="de",
        segments=[
            TranscriptionSegment(
                id=0,
                start=0.0,
                end=1.0,
                text="Frag GPT-6 Soul.",
                words=(TranscriptionWord(start=0.5, end=0.9, text="Soul."),),
            ),
            TranscriptionSegment(id=1, start=1.0, end=2.0, text="Dann Voxelm."),
        ],
        backend_name="cohere",
        model_name="cohere-transcribe-2.0",
    )
    replaced, count = apply_to_result(result, load_replacements(EXAMPLE_RULES))
    assert count == 2
    assert replaced.text == "Frag GPT-6 Sol. Dann Voxhelm."
    assert [segment.text for segment in replaced.segments] == ["Frag GPT-6 Sol.", "Dann Voxhelm."]
    assert replaced.segments[0].words == result.segments[0].words
    assert (replaced.backend_name, replaced.model_name) == ("cohere", "cohere-transcribe-2.0")
    unchanged = TranscriptionResult(text="Hallo", language="de", segments=[])
    assert apply_to_result(unchanged, load_replacements(EXAMPLE_RULES))[0] is unchanged


def test_load_replacements_refuses_unreadable_oversized_and_non_utf8_files(tmp_path) -> None:
    with pytest.raises(ReplacementRulesError, match="cannot read"):
        load_replacements(tmp_path / "missing.txt")
    big = tmp_path / "big.txt"
    big.write_bytes(b"#" * (256 * 1024 + 1))
    with pytest.raises(ReplacementRulesError, match="larger than"):
        load_replacements(big)
    latin = tmp_path / "latin.txt"
    latin.write_bytes("Märchen => Mär".encode("latin-1"))
    with pytest.raises(ReplacementRulesError, match="not UTF-8"):
        load_replacements(latin)
    broken = tmp_path / "broken.txt"
    broken.write_text("Soul => Sol\nnope\n", encoding="utf-8")
    with pytest.raises(ReplacementRulesError, match=r"broken.txt: line 2"):
        load_replacements(broken)


# --- the example rules ------------------------------------------------------------


def test_example_rules_parse() -> None:
    assert len(load_replacements(EXAMPLE_RULES).rules) == 10


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Mach einen Merch Request auf.", "Mach einen Merge Request auf."),
        ("Der Merch-Request ist offen.", "Der Merge Request ist offen."),
        ("Kannst du das merchen?", "Kannst du das mergen?"),
        ("Gemercht werden muss über GitLab.", "Gemergt werden muss über GitLab."),
        ("Reviews mit GPT-6 Soul.", "Reviews mit GPT-6 Sol."),
        ("Frag mal Cloud Code.", "Frag mal Claude Code."),
        ("Sessions im Cloud Desktop.", "Sessions im Claude Desktop."),
        ("Die Voxelm-Datenbank und Voxelem.", "Die Voxhelm-Datenbank und Voxhelm."),
        ("Via Pi Infra und die Pi-Infra-Session.", "Via pyinfra und die pyinfra-Session."),
        ("Ich nutze Voice Inc. für Diktate.", "Ich nutze VoiceInk für Diktate."),
        ("Ist es möglich, dass OpenCloud das kann?", "Ist es möglich, dass OpenClaw das kann?"),
    ],
)
def test_example_rules_fix_the_recurring_mishearings(text: str, expected: str) -> None:
    replaced, count = load_replacements(EXAMPLE_RULES).apply(text)
    assert count >= 1
    assert replaced == expected


@pytest.mark.parametrize(
    "text",
    [
        "Die Cloud ist voll, und der Cloud-Speicher auch.",
        "Das Märchen vom Merch-Stand mit Soulmusik.",
        "Ein Voxelgitter mit Voxeln, Pixel und Pie.",
        "Sol und Sole, Pi und Pie, die Voice und Inc.",
        "Merge Request, mergen, gemergt, Claude Code, OpenClaw und VoiceInk.",
        "We open the cloud console and the merchandise.",
        "She listens to soul music and renders a voxel grid.",
    ],
)
def test_example_rules_leave_other_words_alone(text: str) -> None:
    assert load_replacements(EXAMPLE_RULES).apply(text) == (text, 0)
