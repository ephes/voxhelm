# Vendored German TTS text-normalization rules for the Kokoro "Martin" model.
#
# Source: Godelaune/Kokoro-82M-ONNX-German-Martin (Apache-2.0)
#   https://huggingface.co/Godelaune/Kokoro-82M-ONNX-German-Martin
#   revision a1cba7fbf0e72fbae38f0a3a48ce0dc8e6077804
#   upstream files: german_text_rules.py (data tables) and
#                   onnx-docker/tts_normalizer.py (normalization logic)
#
# The two upstream files are combined here into a single authoritative runtime
# source so deployed preprocessing can never drift from the tested code. Applied
# BEFORE espeak phonemization, for German synthesis only. Only the tables and
# functions the TTS normalization path uses are vendored; the upstream
# wyoming-separator helper patterns are intentionally omitted.
#
# Local deviations from upstream:
# - Sentence-final numbers: upstream reads every "N." followed by a word or the
#   end of text as an ordinal and drops the full stop, merging sentences
#   ("im Jahr 2024. Danach" -> "...vierundzwanzigster Danach"). Here, a bare
#   "N." (no article/preposition prefix) is an ordinal only when a lowercase
#   word follows; otherwise (end of text, a capitalised word, a digit) it is
#   read as a cardinal (or as a year after "Jahr") and the full stop is kept.
#   A prefixed ordinal ("am 3.", "der 1.") stays an ordinal but keeps its full
#   stop at the end of the text or before a capitalised sentence starter
#   (pronoun, article, conjunction or adverb, see SENTENCE_STARTERS).
#   A quantity spoken after "N. " starts with a capital, to count as a digit there.
# - year_to_words reads 1100-1999 as spoken years ("neunzehnhundertneunzig").
# - Numeric substitutions preserve tokens above 64 digits without conversion.
# - Cardinal labels emit their punctuation directly; no text markers are reserved.
# - Date expansions require valid Gregorian calendar components.
# - Clock expansions require a time from 00:00 to 23:59.
# - The "z. B." expansion requires a word boundary after the "B".
# - Units are matched case-sensitively where another case means something else
#   ("5G", "100M", "v. Chr."), one "Mio."/"Mrd." is singular, "m³" is "m3".
# - "/" and a unit from PER_UNITS after a numbered unit, an EUR amount or "°C" is
#   "pro" ("10 m/s"). m², l, mg, kW, Mbit and "ct" before "/kWh" are units too.
# - "S." is "Seite" only as a capital before a number.
# - The later ordinals of "am 5. und 6. Mai", "im 19. und 20. Jahrhundert" or
#   "im 1., 2. und 3. Quartal" take the article or preposition of the first.
# - "des", "einer", "zur", "beim" and "in der" (or another preposition) are ordinal
#   prefixes for "-en" ("des 20. Jahrhunderts", "in der 2. Hälfte"), "jedes" for "-e".
# - Possessives are ordinal prefixes ("zu seinem 50. Geburtstag"); without an ending
#   only before a noun in "-tag" ("sein 50. Geburtstag").
# - "ab", "bis" and "seit" before a named date give "-en" ("ab 1. Januar"), and a
#   feminine one is "einer" after a dative preposition ("vor 1 Std.").
# - Numbers without a known unit lose their separators: "1.500" is "1500", "1,5" is
#   "1 Komma 5" and "3.14" is "3 Punkt 14". The phonemizer cuts the text at them.
# - "€" and "Euro" are read like "EUR".
# - A hyphen or dash between two numbers with a unit is "bis" ("5-10 °C").
# - Abbreviations keep their full stop before a sentence starter ("5 Min. Danach").
from __future__ import annotations

import re
from datetime import date
from decimal import Decimal
from functools import partial

ABBREVIATIONS = (
    (r"\bLfd\.\s*Nr\.", "laufende Nummer"),
    (r"\bz\.\s*$", "zum Beispiel"),
    (r"^\s*b\.\s+", ""),
    (r"\bz\s*\.?\s*b\b\.?", "zum Beispiel"),
    (r"\bzB\b", "zum Beispiel"),
    (r"\betc\.", "ezetera"),
    (r"\busw\.", "und so weiter"),
    (r"\bca\.", "zirka"),
    (r"\bd\.\s*h\.", "das heißt"),
    (r"\bu\.\s*a\.", "unter anderem"),
    (r"\bggf\.", "gegebenenfalls"),
    (r"\bzzgl\.", "zuzüglich"),
    (r"\bDr\.", "Doktor"),
    (r"\bProf\.", "Professor"),
    (r"\bAbk\.", "Abkürzung"),
    (r"\bAbb\.", "Abbildung"),
    (r"\bgeb\.", "geboren"),
    (r"\bbspw\.", "beispielsweise"),
    (r"\bNr\.", "Nummer"),
    (r"\bggü\.", "gegenüber"),
    (r"\bKap\.", "Kapitel"),
    # Only before a page number, not in "9,58 s." or "U.S. Army".
    (r"(?<![\w.])(?-i:S)\.(?=\s*\d)", "Seite"),
    (r"\bAbs\.", "Absatz"),
    (r"\bbzw\.", "beziehungsweise"),
    (r"\bvgl\.", "vergleiche"),
    (r"\bevtl\.", "eventuell"),
    (r"\binkl\.", "inklusive"),
    # "Max." is also a name at the end of a sentence.
    (r"\b(?-i:max)\.", "maximal"),
    # "St. Pauli", not "5 St." for pieces.
    (r"(?<!\d)(?<!\d\s)\b(?-i:St)\.(?=\s*(?-i:[A-ZÄÖÜ]))", "Sankt"),
    (r"\bTsd\.", "Tausend"),
    (r"\bMio\.", "Millionen"),
    (r"\bMrd\.", "Milliarden"),
    (r"\bGmbH\b", "G-M-B-H"),
    (r"\bAG\b", "A-G"),
)

# Tuple: (pattern, singular, plural, gender)
# Longer/more specific patterns first (mAh before mA, kWh before W, ...).
# Matched case-sensitively: "5G" and "100M" are not grams and meters, "50 MA" is
# not milliamperes and "44 v. Chr." is not volts, "mHz" is not mega. (?i:...) admits every spelling
# of a unit that has no such second meaning.
NUMBERED_UNITS = (
    (r"(?i:kWh)", "Kilowattstunde", "Kilowattstunden", "f"),
    (r"(?i:Wh)", "Wattstunde", "Wattstunden", "f"),
    (r"(?i:GHz)", "Gigahertz", "Gigahertz", None),
    (r"(?!mHz)(?i:MHz)", "Megahertz", "Megahertz", None),
    (r"(?i:kHz)", "Kilohertz", "Kilohertz", None),
    (r"(?i:Hz)", "Hertz", "Hertz", None),
    (r"(?i:Std)\.", "Stunde", "Stunden", "f"),
    (r"(?i:Min)\.", "Minute", "Minuten", "f"),
    (r"(?i:Sek)\.", "Sekunde", "Sekunden", "f"),
    (r"h", "Stunde", "Stunden", "f"),
    (r"[Mm]in", "Minute", "Minuten", "f"),
    (r"(?i:Stck)\.", "Stück", "Stück", "n"),
    (r"(?i:mAh)", "Milliamperestunde", "Milliamperestunden", "f"),
    (r"m[Aa]", "Milliampere", "Milliampere", None),
    (r"(?i:kg)", "Kilogramm", "Kilogramm", None),
    (r"mg", "Milligramm", "Milligramm", None),
    (r"g", "Gramm", "Gramm", None),
    (r"(?i:km)", "Kilometer", "Kilometer", None),
    (r"(?i:cm)", "Zentimeter", "Zentimeter", None),
    (r"(?i:mm)", "Millimeter", "Millimeter", None),
    (r"m[3³]", "Kubikmeter", "Kubikmeter", None),
    (r"m[2²]", "Quadratmeter", "Quadratmeter", None),
    (r"m", "Meter", "Meter", None),
    (r"(?i:ltr)\.", "Liter", "Liter", None),
    (r"l", "Liter", "Liter", None),
    # "KW" is also a calendar week.
    (r"kW", "Kilowatt", "Kilowatt", None),
    (r"(?i:W)", "Watt", "Watt", None),
    (r"(?:V|v(?!\.\s*(?:Chr|u\.)))", "Volt", "Volt", None),
    (r"(?i:Mbit)", "Megabit", "Megabit", None),
    # "0,5 ct" alone is also a carat weight.
    (r"ct(?=/(?i:kWh)\b)", "Cent", "Cent", None),
    (r"(?i:Tsd)\.", "Tausend", "Tausend", None),
    (r"(?i:Mio)\.", "Million", "Millionen", "f"),
    (r"(?i:Mrd)\.", "Milliarde", "Milliarden", "f"),
)

# What a numbered unit can be divided by: "10 m/s", "100 kWh/a", "5 g/m³".
# Before anything else the slash is kept ("230 V/50 Hz", "5 km/Halle").
PER_UNITS = (
    (r"s(?:²|\^?2)", "Quadratsekunde"),
    (r"s(?:ec)?", "Sekunde"),
    (r"min", "Minute"),
    (r"[hH]", "Stunde"),
    (r"d", "Tag"),
    (r"a", "Jahr"),
    (r"(?:m[²2][·/]?a|\(m[²2][· ]?a\))", "Quadratmeter und Jahr"),
    (r"(?:m[²2][·/]?K|\(m[²2][· ]?K\))", "Quadratmeter und Kelvin"),
    (r"cm[²2]", "Quadratzentimeter"),
    (r"m[²2]", "Quadratmeter"),
    (r"m[³3]", "Kubikmeter"),
    (r"m", "Meter"),
    (r"km", "Kilometer"),
    (r"100\s*km", "einhundert Kilometer"),
    (r"kg", "Kilogramm"),
    (r"(?i:kWh)", "Kilowattstunde"),
    (r"[lL]", "Liter"),
    *((word, word) for word in "Sekunde Minute Stunde Tag Woche Monat Jahr".split()),
)
# "100 km" only after an energy or liters: "50 km/100 km" lists two distances.
PER_SLASH = r"/(?!(?<![wW][hH]/)(?<!l/)100)"
# With spaces a slash often separates items, so only divisors that are hardly
# anything else count, and not where they label or abbreviate what follows
# ("10 m / h 5 m", "10 m / s. Abb. 3", "5 km / min. 30 Minuten").
PER_SPACED_SLASH = (
    r"\s/\s(?=(?:s(?:ec|²|\^?2)?|min|h|(?i:kWh))(?![\w^])"
    r"(?!(?<!h)\.(?:\s+\S|[\w§])|\s*(?:[=:]|[-−–]?\s*\d)))"
)
# The gas of "120 g CO2/km" stays between the unit and "pro".
PER_UNIT = (
    rf"(?:(?P<gas>\s+CO[2₂])?(?:{PER_SLASH}|{PER_SPACED_SLASH})"
    r"(?P<per>" + "|".join(unit[0] for unit in PER_UNITS) + r")(?![\w^]))?"
)

NUM_TO_WORD = {
    0: "null",
    1: "eins",
    2: "zwei",
    3: "drei",
    4: "vier",
    5: "fünf",
    6: "sechs",
    7: "sieben",
    8: "acht",
    9: "neun",
    10: "zehn",
    11: "elf",
    12: "zwölf",
    13: "dreizehn",
    14: "vierzehn",
    15: "fünfzehn",
    16: "sechzehn",
    17: "siebzehn",
    18: "achtzehn",
    19: "neunzehn",
    20: "zwanzig",
    30: "dreißig",
    40: "vierzig",
    50: "fünfzig",
    60: "sechzig",
    70: "siebzig",
    80: "achtzig",
    90: "neunzig",
}

ORDINAL_TO_WORD = {
    1: "erster",
    2: "zweiter",
    3: "dritter",
    4: "vierter",
    5: "fünfter",
    6: "sechster",
    7: "siebter",
    8: "achter",
    9: "neunter",
    10: "zehnter",
    11: "elfter",
    12: "zwölfter",
    13: "dreizehnter",
    14: "vierzehnter",
    15: "fünfzehnter",
    16: "sechzehnter",
    17: "siebzehnter",
    18: "achtzehnter",
    19: "neunzehnter",
    20: "zwanzigster",
    30: "dreißigster",
}

# Capitalised words that start a new sentence rather than follow an ordinal as
# a noun ("am 3. Danach ..." vs. "der 1. Platz"). Local addition, see header.
SENTENCE_STARTERS = frozenset(
    (
        "aber als auch auf aus bei da dabei dadurch dafür damals damit danach dann "
        "darauf das dass davor dazu dem den denn der deshalb die dies diese dieser "
        "dieses doch dort du ein eine einen einer er es heute hier ich ihr im in jetzt "
        "man mit nach nun oder seit sie so später trotzdem um und vor während wann was "
        "weil wenn wer wie wir wo zum zur"
    ).split()
)

# These often end a sentence; the others need a following word.
CLOSING_ABBREVIATIONS = frozenset(("etc.", "usw.", "tsd.", "mio.", "mrd."))

MONTHS = "januar|februar|märz|april|mai|juni|juli|august|september|oktober|november|dezember"
MONTH_NUMBERS = {month: number for number, month in enumerate(MONTHS.split("|"), start=1)}
MAX_NUMERIC_TOKEN_DIGITS = 64
# Day, month and optional year of a named-month date such as "3. Mai 2024".
# The date ends at any non-word character after the month or year.
# Only 20xx years are spoken; another four-digit year stays literal but still
# decides whether the day exists.
NAMED_DATE = (
    rf"(?P<date_day>\d{{1,2}})\.\s*(?P<month>{MONTHS})"
    r"(?:\s+(?P<year>20\d{2})|(?=\s+(?P<literal_year>\d{4})(?!\w)))?(?!\w)"
)
NAMED_DATE_RE = re.compile(rf"(?i){NAMED_DATE}")
# "der" is a dative or genitive after these. Not "während" and "seit": they are also
# conjunctions ("während der 2. Weltkrieg tobte").
DER_PREPOSITIONS = (
    "ab|an|auf|aus|außerhalb|bei|hinter|in|innerhalb|mit|nach|neben|trotz|über|unter|"
    "von|vor|wegen|zu|zwischen"
)
# Longer prefixes first.
ORDINAL_PREFIX = (
    rf"(?:(?:{DER_PREPOSITIONS})\s+der|am|im|beim|zum|zur|vom|dem|den|der|des|die|das|"
    r"einer|einen|einem|eine|jeden|jedem|jedes|jeder|jede|"
    r"(?:mein|dein|sein|ihr|unser|eur)e[mnrs]?)"
)
# "sein 2. Kind" is "zweites" and "sein 2. Versuch" "zweiter". Only nouns in "-tag"
# are sure to be masculine.
BARE_POSSESSIVES = "mein|dein|sein|ihr|unser|euer"
BARE_POSSESSIVE_PREFIX = rf"(?:{BARE_POSSESSIVES})\s+(?=\d{{1,6}}\.\s+\w*tag\b)"
# Everything before a later ordinal of "am 5. und 6. Mai", "vom 5. Mai bis 6. Juni" or
# "im 1., 2. und 3. Quartal", from the prefix of the first. "ab" counts before a named
# date only: "ab 3. und 4. Klasse" is feminine.
PRECEDING_ORDINALS_RE = re.compile(
    rf"(?i)\b(?P<prefix>{ORDINAL_PREFIX}|"
    rf"(?:ab|bis|seit)(?=\s+\d{{1,2}}\.\s*(?:{MONTHS})(?!\w)))\s+"
    rf"(?:\d{{1,6}}\.(?:\s*(?:{MONTHS})(?:\s+\d{{4}})?)?(?:,|\s+(?:und|oder|bis))\s+)+$"
)


def _ordinal_with_prefix(number: int, prefix: str) -> str:
    """Inflect an ordinal for the lowercase words before it."""
    if prefix.endswith("e") or prefix in {"der", "das", "jeder", "jedes"}:
        return ordinal_weak(number)
    if not prefix or prefix in BARE_POSSESSIVES.split("|"):
        return ordinal_to_words(number)
    return ordinal_dative(number)


def _list_prefix(match: re.Match[str]) -> str:
    """The prefix of the first ordinal when this one continues its list."""
    # Lists are short; looking back over a whole long text would be quadratic.
    start = max(0, match.start() - 200)
    preceding = PRECEDING_ORDINALS_RE.search(match.string, start, match.start())
    return " ".join(preceding.group("prefix").lower().split()) if preceding else ""


def _is_calendar_date(day: int, month: int, year: str | None) -> bool:
    calendar_year = int(year) if year is not None else 0
    try:
        # A yearless 29 February can refer to a leap year; year 0000 (not
        # representable by datetime) is checked like a missing year.
        date(calendar_year or 2000, month, day)
    except ValueError:
        return False
    return True


def _is_named_calendar_date(match: re.Match[str]) -> bool:
    return _is_calendar_date(
        int(match.group("date_day")),
        MONTH_NUMBERS.get(match.group("month").casefold(), 0),
        match.group("year") or match.group("literal_year"),
    )


# Capture the entire numeric spelling so invalid grouping cannot expose a suffix.
QUANTITY_TOKEN = r"(?<!\w)(?<![\d.,][.,])(?<!\d:)([-−]?\d+(?:[.,]+\d+)*)"
GROUPED_QUANTITY_RE = re.compile(r"-?[1-9]\d{0,2}(?:\.\d{3})+(?:,\d+)?")
DECIMAL_QUANTITY_RE = re.compile(r"-?\d+(?:[,.]\d+)?")
EURO_AMOUNT_RE = re.compile(QUANTITY_TOKEN + r"\s*(?:€|(?i:EURO?)\b)" + PER_UNIT)
# Two decimals of another currency are cents: "3,50 Dollar" is not "3 Komma 5 0".
CURRENCY = r"(?:[$£€]|(?:EUR|USD|CHF|GBP|(?:US-)?Dollar|Franken|Pfund|Kronen)\b)"
NUMBER_RE = re.compile(
    rf"(?P<currency>{CURRENCY}\s*)?(?<![:/]){QUANTITY_TOKEN}(?![\d:]|[.,]\d)"
    rf"(?!\s*[Uu]hr\b)(?P<cents>(?=\s*{CURRENCY}))?"
)


def _normalized_quantity(raw: str) -> str | None:
    raw = raw.replace("−", "-")
    if not _supports_numeric_token(raw):
        return None
    if GROUPED_QUANTITY_RE.fullmatch(raw):
        return raw.replace(".", "")
    return raw if DECIMAL_QUANTITY_RE.fullmatch(raw) else None


def _supports_numeric_token(raw: str) -> bool:
    # Count both sides of a decimal together, without converting any digits.
    return len(raw.lstrip("-").replace(",", "").replace(".", "")) <= MAX_NUMERIC_TOKEN_DIGITS


def number_to_words(number: int) -> str:
    """Return a German spoken form for common cardinal numbers."""
    if number < 0:
        return f"minus {number_to_words(abs(number))}"

    if number in NUM_TO_WORD:
        return NUM_TO_WORD[number]

    if number < 100:
        ones = number % 10
        tens = number - ones
        one_word = "ein" if ones == 1 else NUM_TO_WORD[ones]
        return f"{one_word}und{NUM_TO_WORD[tens]}"

    if number < 1000:
        hundreds = number // 100
        rest = number % 100
        prefix = "einhundert" if hundreds == 1 else f"{number_to_words(hundreds)}hundert"
        return prefix if rest == 0 else f"{prefix}{number_to_words(rest)}"

    if number < 1_000_000:
        thousands = number // 1000
        rest = number % 1000
        prefix = "eintausend" if thousands == 1 else f"{number_to_words(thousands)}tausend"
        return prefix if rest == 0 else f"{prefix}{number_to_words(rest)}"

    return str(number)


def ordinal_to_words(number: int) -> str:
    if number in ORDINAL_TO_WORD:
        return ORDINAL_TO_WORD[number]
    if number < 1_000_000:
        if number < 100:
            return f"{number_to_words(number)}ster"

        cardinal = number_to_words(number)
        suffix_number = number % 100
        if suffix_number == 0:
            return f"{cardinal}ster"

        suffix_cardinal = number_to_words(suffix_number)
        if not cardinal.endswith(suffix_cardinal):
            return f"{cardinal}ster"

        return f"{cardinal[: -len(suffix_cardinal)]}{ordinal_to_words(suffix_number)}"
    return f"{number}."


def ordinal_dative(number: int) -> str:
    word = ordinal_to_words(number)
    if word.endswith("er"):
        return f"{word[:-2]}en"
    if word.endswith("ster"):
        return f"{word[:-2]}en"
    return word


def ordinal_weak(number: int) -> str:
    word = ordinal_to_words(number)
    return word[:-1] if word.endswith("er") else word


def year_to_words(year: str | int) -> str:
    year_int = int(year)
    if 1100 <= year_int < 2000:
        century, rest = divmod(year_int, 100)
        prefix = f"{number_to_words(century)}hundert"
        return prefix if rest == 0 else f"{prefix}{number_to_words(rest)}"
    if 2000 <= year_int < 2100:
        rest = year_int - 2000
        return "zweitausend" if rest == 0 else f"zweitausend{number_to_words(rest)}"
    return number_to_words(year_int) if year_int < 1_000_000 else str(year)


def decimal_to_words(raw_value: str) -> str:
    normalized = raw_value.replace(".", ",")
    if "," not in normalized:
        return number_to_words(int(normalized))

    integer_part, decimal_part = normalized.split(",", 1)
    integer_word = number_to_words(int(integer_part or "0"))
    decimal_words = " ".join(
        number_to_words(int(digit)) for digit in decimal_part if digit.isdigit()
    )
    return f"{integer_word} komma {decimal_words}".strip()


def _number_word_with_gender(raw: str, gender: str | None) -> str:
    prefix = "minus " if raw.startswith("-") else ""
    unsigned = raw.lstrip("-")

    if re.fullmatch(r"0*1", unsigned):
        if gender == "f":
            return f"{prefix}eine"
        return f"{prefix}ein"

    return f"{prefix}{decimal_to_words(unsigned)}"


def _unit_form(raw: str, singular: str, plural: str) -> str:
    if plural in {"Millionen", "Milliarden"} and not raw.lstrip("-").isdigit():
        return plural  # "1,0 Millionen"
    if Decimal(raw.replace(",", ".")).copy_abs() == 1:
        return singular
    return plural


def _after_number(match: re.Match[str], words: str) -> str:
    # The ordinal rule must not take the now lowercase number for a word that
    # continues the sentence ("im Jahr 1990. 80 m² sind ...").
    before = match.string[: match.start()]
    stripped = before.rstrip()
    if stripped != before and stripped.endswith(".") and stripped[-2:-1].isdigit():
        return words[0].upper() + words[1:]
    return words


def _starts_sentence(text: str, position: int) -> bool:
    word = re.compile(r"\s+(\w+)").match(text, position)
    return word is not None and word[1][0].isupper() and word[1].lower() in SENTENCE_STARTERS


def _keep_full_stop(match: re.Match[str], words: str) -> str:
    """Add the full stop of an abbreviation that also ends the sentence."""
    ends = match.group(0).endswith(".") and _starts_sentence(match.string, match.end())
    return f"{words}." if ends else words


def _numbered_unit_suffix(unit_pattern: str) -> str:
    if unit_pattern.endswith(r"\."):
        return unit_pattern + r"(?![\w-])"
    return unit_pattern + r"(?=\b|[.,!?])"


def _per_unit_words(match: re.Match[str]) -> str:
    per = match.group("per")
    if per is None:
        return ""
    word = next(word for pattern, word in PER_UNITS if re.fullmatch(pattern, per))
    return f"{match.group('gas') or ''} pro {word}"


PHYSICAL_QUANTITY_RE = re.compile(
    QUANTITY_TOKEN
    + r"\s*(?:°|"
    + "|".join(_numbered_unit_suffix(unit[0]) for unit in NUMBERED_UNITS)
    + ")"
)
UNIT_AHEAD = (
    r"\s*(?:[%°€]|"
    r"(?:Grad|Prozent|Euro|EUR|(?:US-)?Dollar|Sekunden?|Minuten?|Stunden?|Tagen?|Wochen?|"
    r"Monaten?|Jahren?|Meter|Kilometer|Zentimeter|Millimeter|Gramm|Kilogramm|Kilo|"
    r"Liter|Tausend|Millionen|Milliarden|[Mm]al)\b|"
    + "|".join(_numbered_unit_suffix(unit[0]) for unit in NUMBERED_UNITS)
    + ")"
)
# "5-10 °C", "20–30 %", "8:30-10 Uhr" and "18:00-20:00", but not "2020-2024",
# "0221-123456" or, with spaces, "Zimmer 5 - 10 Minuten entfernt".
RANGE_NUMBER = r"(?:\d{1,2}:\d{2}|\d+(?:[.,]\d+)*)"
RANGE_RE = re.compile(
    rf"(?<![\w.,:/−–-])([-−]?{RANGE_NUMBER})[-–](?:(?={RANGE_NUMBER}\s*[Uu]hr\b)|"
    rf"(?<=:\d\d[-–])(?=\d{{1,2}}:\d{{2}}(?![\d:]))|(?={RANGE_NUMBER}{UNIT_AHEAD}))"
)
# "50 000 Euro": without a unit the groups can be two numbers.
SPACED_GROUPS_RE = re.compile(
    rf"(?<![\w.,:])[1-9]\d{{0,2}}(?:[ \u00a0\u202f]\d{{3}})+(?=(?:,\d+)?{UNIT_AHEAD})"
)
# "9.30, 11.00 und 14.30 Uhr" or "18.30 h": "Uhr" after the last makes all of them times.
# Bounded, because each number of a long list starts a new search.
CLOCK_HOUR = r"(?:[01]?\d|2[0-3])"
DOTTED_CLOCK_RE = re.compile(rf"(?<![\w.,:])({CLOCK_HOUR})\.([0-5]\d)(?![\d.])")
CLOCK_LIST_RE = re.compile(
    # "Am 3.10, 18.30 Uhr" starts with a date.
    rf"(?<![\w.,:])(?<![Aa]m )(?<![Vv]om ){CLOCK_HOUR}\.[0-5]\d"
    r"(?:(?:,\s*|\s*[-–]\s*|\s+(?:bis|und|oder|sowie)\s+(?:um\s+)?)"
    rf"{CLOCK_HOUR}(?:[.:][0-5]\d)?){{0,9}}(?=\s*[Uu]hr\b)"
    r"|(?<![\w.,:])(?:[01]\d|2[0-3])\.[0-5]\d(?=\s*h\b)"
)
# "(ab 20:00)" is a time, "28:25 (14:12)" is a score.
CLOCK_PREPOSITION_RE = re.compile(r"(?i)\b(?:um|ab|gegen|bis|von|seit|vor|nach)\s+$")
DEGREE_QUANTITY_RE = re.compile(QUANTITY_TOKEN + r"\s*°(?:\s*([Cc])\b" + PER_UNIT + ")?")


# "vor 1 Std.", "mit 1 Mio."; "für" and "um" take the accusative "eine". "in" takes the
# dative only for a time: "in 1 Min.", but "in 1 Mio. Teile".
DATIVE_PREPOSITION_RE = re.compile(r"(?i)\b(?:ab|aus|bei|mit|nach|seit|von|vor|zu|(in))\s+$")

# One pass over all units, so that a rule sees the original text on both sides.
UNIT_GROUPS = (
    "(?:"
    + "|".join(
        f"(?P<unit{index}>{_numbered_unit_suffix(unit[0])})"
        for index, unit in enumerate(NUMBERED_UNITS)
    )
    + ")"
    + PER_UNIT
)
NUMBERED_UNIT_RE = re.compile(QUANTITY_TOKEN + r"\s*" + UNIT_GROUPS)
# "1:30 Std.", "5:30 min/km" or "1:50 m": the digits stay. "18:30 h" is a clock time.
COLON_UNIT_RE = re.compile(r"(?<!\w)(?<!\d:)(\d{1,2}:\d{2})\s*(?!h\b)" + UNIT_GROUPS)
UNIT_WORDS = "|".join(sorted({unit[2] for unit in NUMBERED_UNITS}, key=len, reverse=True))


def _matched_unit(match: re.Match[str]) -> tuple[str, str, str, str | None]:
    return next(
        unit for index, unit in enumerate(NUMBERED_UNITS) if match.group(f"unit{index}") is not None
    )


def _normalize_numbered_units(text: str) -> str:
    def replace_unit(match: re.Match[str]) -> str:
        raw = _normalized_quantity(match.group(1))
        if raw is None:
            return match.group(0)
        _, singular, plural, gender = _matched_unit(match)
        number_word = _number_word_with_gender(raw, gender)
        if number_word.endswith("eine"):
            dative = DATIVE_PREPOSITION_RE.search(
                match.string, max(0, match.start() - 20), match.start()
            )
            if dative and (not dative[1] or singular in {"Stunde", "Minute", "Sekunde"}):
                number_word += "r"
        unit_word = _unit_form(raw, singular, plural)
        words = f"{number_word} {unit_word}{_per_unit_words(match)}"
        return _keep_full_stop(match, _after_number(match, words))

    def replace_colon_unit(match: re.Match[str]) -> str:
        words = f"{match.group(1)} {_matched_unit(match)[2]}{_per_unit_words(match)}"
        return _keep_full_stop(match, words)

    text = COLON_UNIT_RE.sub(replace_colon_unit, text)
    return NUMBERED_UNIT_RE.sub(replace_unit, text)


def _normalize_euro_amounts(text: str) -> str:
    def replace_euro_amount(match: re.Match[str]) -> str:
        raw = _normalized_quantity(match.group(1))
        if raw is None:
            return match.group(0)
        euros_raw, _, cents_raw = raw.replace(".", ",").partition(",")
        per = _per_unit_words(match)
        if not 1 <= len(cents_raw) <= 2:
            return _after_number(match, f"{_number_word_with_gender(raw, None)} Euro{per}")

        euros_word = _number_word_with_gender(euros_raw, None)
        cents = int(cents_raw.ljust(2, "0"))
        if cents == 0:
            return _after_number(match, f"{euros_word} Euro{per}")
        return _after_number(match, f"{euros_word} Euro {number_to_words(cents)}{per}")

    return EURO_AMOUNT_RE.sub(replace_euro_amount, text)


def _normalize_ranges(text: str) -> str:
    text = CLOCK_LIST_RE.sub(lambda match: DOTTED_CLOCK_RE.sub(r"\1:\2", match[0]), text)
    text = SPACED_GROUPS_RE.sub(lambda match: re.sub(r"\s", "", match[0]), text)
    return RANGE_RE.sub(r"\1 bis ", text)


def _normalize_plain_numbers(text: str) -> str:
    """Remove the separators inside numbers, at which the phonemizer cuts the text."""

    def replace_number(match: re.Match[str]) -> str:
        currency = match.group("currency") or ""
        raw = _normalized_quantity(match.group(2))
        if raw is None or not re.search(r"[.,]", match.group(2)):
            return match.group(0)
        day, dot, month = raw.partition(".")
        if dot and match.string.startswith(".", match.end()) and int(month) <= 12:
            return match.group(0)  # "31.4." looks like a date, but is none.
        is_amount = currency or match.group("cents") is not None
        if is_amount and re.search(r"[.,]\d\d$", raw):
            return f"{currency}{raw}"
        whole, comma, decimals = raw.partition(",")
        if comma:
            return f"{currency}{whole} Komma {' '.join(decimals)}"
        return f"{currency}{raw.replace('.', ' Punkt ')}"

    return NUMBER_RE.sub(replace_number, text)


def _normalize_cardinal_label_numbers(text: str) -> str:
    """Read label numbers as cardinals, not ordinals, before sentence boundaries."""
    label_pattern = r"(Nummer|laufende\s+Nummer|Gleis|Kapitel|Absatz|Seite)"

    def replace_label_number(match: re.Match[str]) -> str:
        label = match.group(1)
        number = int(match.group(2))
        # The bounded label number is now a word, so later numeric patterns
        # cannot consume its full stop. No sentinel or restoration is needed.
        return f"{label} {number_to_words(number)}."

    return re.sub(
        rf"(?i)\b{label_pattern}\s+(\d{{1,6}})\.(?=\s|$)",
        replace_label_number,
        text,
    )


def normalize_german_text(text: str) -> str:
    """Make German assistant text easier for Kokoro/espeak to pronounce."""
    if not text:
        return text

    text = _normalize_ranges(text)
    text = _normalize_euro_amounts(text)
    text = _normalize_numbered_units(text)

    def replace_abbreviation(match: re.Match[str], words: str) -> str:
        if match.group(0).lower() in CLOSING_ABBREVIATIONS:
            return _keep_full_stop(match, words)
        return words

    for pattern, replacement in ABBREVIATIONS:
        text = re.sub(
            pattern, partial(replace_abbreviation, words=replacement), text, flags=re.IGNORECASE
        )

    text = _normalize_cardinal_label_numbers(text)

    def replace_degree(match: re.Match[str]) -> str:
        raw = _normalized_quantity(match.group(1))
        if raw is None:
            return match.group(0)
        value = _number_word_with_gender(raw, None)
        unit = "Grad Celsius" if match.group(2) else "Grad"
        return _after_number(match, f"{value} {unit}{_per_unit_words(match)}")

    def replace_numeric_date(match: re.Match[str]) -> str:
        prefix = match.group(1) or ""
        day = int(match.group(2))
        month = int(match.group(3))
        year = match.group(4)
        # A malformed quantity can have the same spelling as a numeric date.
        numeric_start = match.start(2)
        if EURO_AMOUNT_RE.match(match.string, numeric_start) or PHYSICAL_QUANTITY_RE.match(
            match.string, numeric_start
        ):
            return match.group(0)
        if not _is_calendar_date(day, month, year or match.group(5)):
            return match.group(0)

        ordinal = ordinal_weak if prefix.strip().lower() == "der" else ordinal_dative
        result = f"{prefix}{ordinal(day)} {ordinal(month)}"
        if year:
            result += f" {year_to_words(year)}"
        return _keep_full_stop(match, result)

    def replace_text_date(match: re.Match[str]) -> str:
        prefix_full = match.group("date_prefix") or ""
        day = int(match.group("date_day"))
        month = match.group("month")
        year = match.group("year")
        if not _is_named_calendar_date(match):
            return match.group(0)
        prefix = prefix_full.strip().lower() or _list_prefix(match)
        day_word = _ordinal_with_prefix(day, prefix)

        result = f"{prefix_full}{day_word} {month}"
        if year:
            result += f" {year_to_words(year)}"
        return result

    def replace_time(match: re.Match[str]) -> str:
        hour = int(match.group(1))
        minute = int(match.group(2))
        if hour >= 24 or minute >= 60:
            return match.group(0)
        if match.group("bracket") is not None and not CLOCK_PREPOSITION_RE.search(
            match.string, max(0, match.start() - 10), match.start()
        ):
            return match.group(0)
        hour_word = "ein" if hour == 1 else number_to_words(hour)
        if minute == 0:
            return f"{hour_word} Uhr"
        return f"{hour_word} Uhr {number_to_words(minute)}"

    def replace_text_date_or_ordinal(match: re.Match[str]) -> str:
        if match.group("month") is not None:
            # Consume the whole candidate even when invalid, so its day cannot
            # be rewritten as a standalone ordinal.
            return replace_text_date(match)

        prefix_full = match.group("ordinal_prefix") or ""
        prefix = prefix_full.strip().lower() or _list_prefix(match)
        raw_number = match.group("ordinal_number")
        number = int(raw_number)

        following = match.string[match.end() :].lstrip()
        if following.startswith(","):
            # The first of a list; without a prefix nothing says how to read it.
            return f"{prefix_full}{_ordinal_with_prefix(number, prefix)}" if prefix else match[0]
        next_word = re.match(r"\w+", following)
        before_capital = next_word is not None and next_word.group(0)[0].isupper()
        before_lowercase = next_word is not None and next_word.group(0)[0].islower()
        following_date = NAMED_DATE_RE.match(following)
        if following_date is not None and _is_named_calendar_date(following_date):
            # The same pass speaks that date as a lowercase ordinal word.
            before_capital, before_lowercase = False, True

        if not prefix:
            if before_lowercase:
                return ordinal_to_words(number)
            preceding = match.string[: match.start()]
            if (
                len(raw_number) == 4
                and 1000 <= number < 2100
                and re.search(r"(?i)\bJahre?s?\s+$", preceding)
            ):
                return f"{year_to_words(number)}."
            return f"{number_to_words(number)}."

        keep_stop = not following or (
            next_word is not None
            and before_capital
            and next_word.group(0).lower() in SENTENCE_STARTERS
        )

        word = _ordinal_with_prefix(number, prefix)
        return f"{prefix_full}{word}{'.' if keep_stop else ''}"

    text = DEGREE_QUANTITY_RE.sub(replace_degree, text)
    text = re.sub(
        r"(?i)(?<!\w)(?<!\d[.:])(am\s+|der\s+|den\s+|zum\s+|vom\s+|bis\s+zum\s+|"
        r"jeden\s+)?"
        # Only 20xx years are spoken; another four-digit year stays literal
        # but still decides whether the day exists.
        r"(\d{1,2})\.(\d{1,2})\.(?:\s*(20\d{2})|(?=\s*(\d{4})(?!\w)))?"
        r"(?!\.\d)(?=\s|[.,!?]|$)",
        replace_numeric_date,
        text,
    )
    text = re.sub(
        # Not the start of "1:02:03", "12:30.5" or "16:10-Format", nor "3:45 Minuten" or
        # "1:30 bis 2 Stunden".
        r"(?<!\w)(?<!\d:)(\d{1,2}):(\d{2})(?:\s*(?:[Uu]hr|h)\b|"
        rf"(?!\.\d|(?:\s+bis\s+\S+)?\s*(?:{UNIT_WORDS}|Std|Sek)\b)(?=[\s.,!?;]|$|(?P<bracket>\))))",
        replace_time,
        text,
    )
    text = _normalize_plain_numbers(text)
    text = re.sub(
        r"(?i)(?<!\w)(?<!\d[.:])(?:"
        r"(?P<date_prefix>am\s+|der\s+|des\s+|die\s+|das\s+|den\s+|zum\s+|vom\s+|dem\s+|"
        r"bis\s+zum\s+|jeden\s+|ab\s+|bis\s+|seit\s+)?"
        + NAMED_DATE
        + r"|(?P<ordinal_prefix>nach\s+der\s+gefühlt\s+|"
        + rf"{ORDINAL_PREFIX}\s+|{BARE_POSSESSIVE_PREFIX})?"
        # An ordinal prefix such as "im" can begin before a named date.
        rf"(?!\d{{1,2}}\.\s*(?:{MONTHS})(?!\w))"
        r"(?P<ordinal_number>\d{1,6})\.(?=\s+\w|$|,\s+\d{1,6}\.(?:[\s,]|$)))",
        replace_text_date_or_ordinal,
        text,
    )
    text = re.sub(r"(?i)\bHbf\b\.?", lambda match: _keep_full_stop(match, "Hauptbahnhof"), text)
    text = re.sub(r"(?i)\bEUR\b", "Euro", text)

    return text
