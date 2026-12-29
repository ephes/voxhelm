from __future__ import annotations

import pytest

from synthesis.german_text_rules import normalize_german_text, year_to_words


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Das Beispiel heißt z. Bausch.", "Das Beispiel heißt z. Bausch."),
        ("Das Beispiel heißt z.Bausch.", "Das Beispiel heißt z.Bausch."),
        ("Das gilt z. B. heute.", "Das gilt zum Beispiel heute."),
        ("Das gilt z.B., auch morgen.", "Das gilt zum Beispiel, auch morgen."),
        ("Das gilt zB heute.", "Das gilt zum Beispiel heute."),
        ("Das gilt z. B..", "Das gilt zum Beispiel."),
        ("Das gilt z.\nB. heute.", "Das gilt zum Beispiel heute."),
        ("Das gilt z.", "Das gilt zum Beispiel"),
        ("B. heute.", "heute."),
    ],
)
def test_zum_beispiel_abbreviation_requires_a_complete_b(text: str, expected: str) -> None:
    assert normalize_german_text(text) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        # Sentence-final numbers are cardinals (or years) and keep their full stop.
        (
            "Das war im Jahr 2024. Danach kam mehr.",
            "Das war im Jahr zweitausendvierundzwanzig. Danach kam mehr.",
        ),
        ("Er wurde 80. Seine Frau auch.", "Er wurde achtzig. Seine Frau auch."),
        ("Die Antwort ist 42.", "Die Antwort ist zweiundvierzig."),
        ("Er kam um 5 vor 12.", "Er kam um 5 vor zwölf."),
        (
            "Im Jahr 1990. Dann kam die Wende.",
            "Im Jahr neunzehnhundertneunzig. Dann kam die Wende.",
        ),
        ("Er zählte bis 1.", "Er zählte bis eins."),
        # Also before a quantity, whose number is a word by then.
        (
            "Aus dem Jahr 1990. 80 m² sind frei.",
            "Aus dem Jahr neunzehnhundertneunzig. Achtzig Quadratmeter sind frei.",
        ),
        ("Er wurde 80. 5 EUR blieben.", "Er wurde achtzig. Fünf Euro blieben."),
        (
            "Es war 1990. -5 °C draußen.",
            "Es war eintausendneunhundertneunzig. Minus fünf Grad Celsius draußen.",
        ),
        ("Er wurde 80. 2024 feierte er wieder.", "Er wurde achtzig. 2024 feierte er wieder."),
        ("Sie wurde 3.\nDanach nichts.", "Sie wurde drei.\nDanach nichts."),
        # Real ordinals stay ordinals.
        ("Der 1. Platz geht an Anna.", "Der erste Platz geht an Anna."),
        ("Wir treffen uns am 3. Oktober.", "Wir treffen uns am dritten Oktober."),
        ("Das ist der 2. Versuch.", "Das ist der zweite Versuch."),
        ("Sie kam 3. ins Ziel.", "Sie kam dritter ins Ziel."),
        ("Er kam im 5. Anlauf.", "Er kam im fünften Anlauf."),
        # Prefixed ordinals keep the full stop at a sentence boundary.
        ("Wir treffen uns am 3.", "Wir treffen uns am dritten."),
        (
            "Das Treffen ist am 3. Danach reisen wir ab.",
            "Das Treffen ist am dritten. Danach reisen wir ab.",
        ),
        # Dates, times and label numbers were already right.
        (
            "Am 3.10.2024 war Feiertag.",
            "Am dritten zehnten zweitausendvierundzwanzig war Feiertag.",
        ),
        ("Um 12:30 Uhr.", "Um zwölf Uhr dreißig."),
        ("Gleis Nr. 4.", "Gleis Nummer vier."),
    ],
)
def test_normalize_german_text_numbers(text: str, expected: str) -> None:
    assert normalize_german_text(text) == expected


@pytest.mark.parametrize(
    "text",
    [
        "Version 1.13.2024.",
        "Version 1.2.3.4.",
        "Am 0.12.2024.",
        "Am 1.0.",
        "Am 31.4.2024.",
        "Am 29.2.2023.",
        "Am 31. April 2024.",
        "Am 29. FEBRUAR 2023.",
        "Am 30. Februar.",
        "Im 31. April 2024.",
        "Nach der 31. April 2024.",
        "Am 29. Februar 1900 war es.",
        "Am 29.2.2100.",
        "Am 29.2. 2100 war es.",
        "Am 31. April 1990 war es.",
        # A year followed by other punctuation still decides the check.
        "Am 29. Februar 1900; danach.",
        "Am 29. Februar 2023; danach.",
        "Am 29.2. 2023; danach.",
        "am 31. April; danach.",
        "am 31. April: danach.",
        "Am 31. April 2024) danach.",
    ],
)
def test_invalid_german_dates_remain_literal(text: str) -> None:
    assert normalize_german_text(text) == text


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        # A valid named date after an ordinal is read as its spoken ordinal word.
        ("Platz 1. 3. Mai war gut.", "Platz erster dritter Mai war gut."),
        ("Platz 1. 31. April war gut.", "Platz eins. 31. April war gut."),
    ],
)
def test_ordinal_before_named_date(text: str, expected: str) -> None:
    assert normalize_german_text(text) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        # The later ordinals of a list are inflected like the first.
        ("Im 19. und 20. Jahrhundert.", "Im neunzehnten und zwanzigsten Jahrhundert."),
        ("Vom 18. bis 20. Jahrhundert.", "Vom achtzehnten bis zwanzigsten Jahrhundert."),
        ("Die 1. und 2. Bundesliga.", "Die erste und zweite Bundesliga."),
        ("In der 5. oder 6. Woche.", "In der fünften oder sechsten Woche."),
        ("Am 3. und 4. Danach nicht.", "Am dritten und vierten. Danach nicht."),
        ("Im 1., 2. und 3. Quartal.", "Im ersten, zweiten und dritten Quartal."),
        ("Am 5., 6. und 7. Mai.", "Am fünften, sechsten und siebten Mai."),
        # Genitive and dative.
        ("Mitte des 20. Jahrhunderts.", "Mitte des zwanzigsten Jahrhunderts."),
        ("Am Abend des 24. Dezember.", "Am Abend des vierundzwanzigsten Dezember."),
        ("In der 2. Hälfte.", "In der zweiten Hälfte."),
        (
            "Im 1., 2., 3. und 4. Quartal.",
            "Im ersten, zweiten, dritten und vierten Quartal.",
        ),
        ("Ab der 3. Klasse.", "Ab der dritten Klasse."),
        ("Seit der 2. Weltkrieg vorbei ist.", "Seit der zweite Weltkrieg vorbei ist."),
        ("Von der 1. bis zur 4. Klasse.", "Von der ersten bis zur vierten Klasse."),
        ("Beim 3. Versuch.", "Beim dritten Versuch."),
        ("Mit einer 2. Impfung.", "Mit einer zweiten Impfung."),
        ("Jedes 3. Kind.", "Jedes dritte Kind."),
        ("Die Punkte 1., 2. und 3. gelten.", "Die Punkte 1., zweiter und dritter gelten."),
        # Unchanged: nominative, "während" as a conjunction, a list that is none.
        ("Der 2. Weltkrieg.", "Der zweite Weltkrieg."),
        ("Während der 2. Weltkrieg tobte.", "Während der zweite Weltkrieg tobte."),
        ("Die 3. Auflage.", "Die dritte Auflage."),
        ("Jeder 3. Deutsche.", "Jeder dritte Deutsche."),
        ("Platz 1. und 2. Danach nichts.", "Platz erster und zwei. Danach nichts."),
        (
            "Am 3. Mai. Er wurde 80. Seine Frau auch.",
            "Am dritten Mai. Er wurde achtzig. Seine Frau auch.",
        ),
    ],
)
def test_ordinals_take_the_case_of_their_article(text: str, expected: str) -> None:
    assert normalize_german_text(text) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Zu seinem 50. Geburtstag.", "Zu seinem fünfzigsten Geburtstag."),
        ("Sie feiert ihren 80. Geburtstag.", "Sie feiert ihren achtzigsten Geburtstag."),
        ("Ende ihres 3. Lebensjahres.", "Ende ihres dritten Lebensjahres."),
        ("Mit seiner 2. Frau.", "Mit seiner zweiten Frau."),
        ("Seine 2. Frau.", "Seine zweite Frau."),
        ("Unsere 3. Folge.", "Unsere dritte Folge."),
        ("In eurem 1. Jahr.", "In eurem ersten Jahr."),
        (
            "Zu seinem 50. und 60. Geburtstag.",
            "Zu seinem fünfzigsten und sechzigsten Geburtstag.",
        ),
        ("Er nahm ihren 2. Danach ging er.", "Er nahm ihren zweiten. Danach ging er."),
        # Without an ending the noun decides: "-tag" is always masculine.
        ("Sein 50. Geburtstag war schön.", "Sein fünfzigster Geburtstag war schön."),
        ("Unser 10. Hochzeitstag.", "Unser zehnter Hochzeitstag."),
        ("Ihr 3. Tag.", "Ihr dritter Tag."),
        # Unchanged: "erstes" needs the gender of the noun.
        ("Mein 1. Auto.", "Mein eins. Auto."),
        ("Das muss sein 50. Tagsüber geht es.", "Das muss sein fünfzig. Tagsüber geht es."),
    ],
)
def test_ordinals_after_possessives(text: str, expected: str) -> None:
    assert normalize_german_text(text) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Ab 1. Januar gilt das.", "Ab ersten Januar gilt das."),
        ("Bis 3. Mai 2026.", "Bis dritten Mai zweitausendsechsundzwanzig."),
        ("Seit 1. Januar.", "Seit ersten Januar."),
        ("Ab 1. Januar oder 1. Februar.", "Ab ersten Januar oder ersten Februar."),
        ("Ab 3. und 4. Klasse.", "Ab dritter und vier. Klasse."),
        ("Vom 5. Mai bis 6. Juni.", "Vom fünften Mai bis sechsten Juni."),
        ("Bis zum 6. Mai.", "Bis zum sechsten Mai."),
        ("Bis 31. April.", "Bis 31. April."),
        ("Vor 1 Std. kam er.", "Vor einer Stunde kam er."),
        ("In 1 Min. geht es los.", "In einer Minute geht es los."),
        ("Mit 1 Mio. Euro.", "Mit einer Million Euro."),
        ("Bei 1 Mio. Euro.", "Bei einer Million Euro."),
        ("Bis zu 1 Std. lang.", "Bis zu einer Stunde lang."),
        # Unchanged: accusative, no preposition, not a one.
        ("Er teilt sie in 1 Mio. Teile.", "Er teilt sie in eine Million Teile."),
        ("Für 1 Std. weg.", "Für eine Stunde weg."),
        ("Davor 1 Std. Pause.", "Davor eine Stunde Pause."),
        ("Vor 21 Std. kam er.", "Vor einundzwanzig Stunden kam er."),
        ("Mit 1 kg Mehl.", "Mit ein Kilogramm Mehl."),
    ],
)
def test_case_after_prepositions(text: str, expected: str) -> None:
    assert normalize_german_text(text) == expected


@pytest.mark.parametrize("text", ["Am 3.4.1990.", "Am 3.4.3000."])
def test_glued_non_20xx_years_are_not_expanded(text: str) -> None:
    # The numeric date rule only accepts a directly attached 20xx year.
    assert normalize_german_text(text) == text


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (
            "Am 29.2.2024 geht es los.",
            "Am neunundzwanzigsten zweiten zweitausendvierundzwanzig geht es los.",
        ),
        (
            "Am 29. FeBrUaR 2024 geht es los.",
            "Am neunundzwanzigsten FeBrUaR zweitausendvierundzwanzig geht es los.",
        ),
        ("Am 29.2. geht es los.", "Am neunundzwanzigsten zweiten geht es los."),
        ("Am 29. Februar geht es los.", "Am neunundzwanzigsten Februar geht es los."),
        # Years outside 2000-2099 are not spoken, but still validate the day.
        ("Am 1. Mai 1990 war es.", "Am ersten Mai 1990 war es."),
        ("Am 1. Mai 0012 war es.", "Am ersten Mai 0012 war es."),
        ("Am 1.5. 0000 war es.", "Am ersten fünften 0000 war es."),
        ("Am 29. Februar 1996 war es.", "Am neunundzwanzigsten Februar 1996 war es."),
        ("Am 29.2. 1996 war es.", "Am neunundzwanzigsten zweiten 1996 war es."),
        (
            "Am 29. Februar 2024; danach.",
            "Am neunundzwanzigsten Februar zweitausendvierundzwanzig; danach.",
        ),
        # A named date ends at any non-word character after the month.
        ("Am 3. Mai: danach.", "Am dritten Mai: danach."),
        ("(3. Mai) war gut.", "(dritter Mai) war gut."),
        # A number glued to letters is not a year.
        (
            "Am 29. Februar 2023er Riesling verkosten.",
            "Am neunundzwanzigsten Februar 2023er Riesling verkosten.",
        ),
        ("Am 29.2. 2023er Riesling.", "Am neunundzwanzigsten zweiten 2023er Riesling."),
    ],
)
def test_valid_german_dates_are_spoken(text: str, expected: str) -> None:
    assert normalize_german_text(text) == expected


@pytest.mark.parametrize(
    "text",
    [
        "Stand 12:60 im Spiel.",
        "Wert 25:30 Uhr.",
        "Wert 12:99. Danach geht es weiter.",
        "Wert 24:00.",
        "Protokoll 1:02:03.",
        "Protokoll 12:30.5.",
    ],
)
def test_non_clock_colon_notation_remains_literal(text: str) -> None:
    assert normalize_german_text(text) == text


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Um 00:00.", "Um null Uhr."),
        ("Um 23:59 Uhr.", "Um dreiundzwanzig Uhr neunundfünfzig."),
        ("Um 1:00 Uhr.", "Um ein Uhr."),
    ],
)
def test_valid_german_clock_times_are_spoken(text: str, expected: str) -> None:
    assert normalize_german_text(text) == expected


@pytest.mark.parametrize(
    ("year", "expected"),
    [
        (1990, "neunzehnhundertneunzig"),
        (1800, "achtzehnhundert"),
        (2000, "zweitausend"),
        (2024, "zweitausendvierundzwanzig"),
        (1066, "eintausendsechsundsechzig"),
    ],
)
def test_year_to_words(year: int, expected: str) -> None:
    assert year_to_words(year) == expected


@pytest.mark.parametrize("raw", ["9" * 5000, "9" * 5000 + ",25", "1," + "9" * 5000])
@pytest.mark.parametrize("suffix", ["kg", "Min.", "EUR", "°C", "°"])
def test_oversized_numeric_tokens_remain_literal(raw: str, suffix: str) -> None:
    # The final EUR abbreviation expansion is independent of number pronunciation.
    expected_suffix = "Euro" if suffix == "EUR" else suffix
    assert normalize_german_text(f"Wert -{raw} {suffix}") == f"Wert -{raw} {expected_suffix}"


def test_numeric_token_digit_budget_boundary() -> None:
    assert normalize_german_text(f"{'0' * 63}1 kg") == "ein Kilogramm"
    assert normalize_german_text(f"{'0' * 64}1 kg") == f"{'0' * 64}1 kg"
    # Count both sides of the separator, including the specialized EUR rule.
    assert normalize_german_text(f"{'0' * 61}1,05 EUR") == "ein Euro fünf"
    assert normalize_german_text(f"{'0' * 62}1,05 EUR") == f"{'0' * 62}1,05 Euro"


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Text __GODE_CARDINAL_DOT__ Ende", "Text __GODE_CARDINAL_DOT__ Ende"),
        (
            "__GODE_CARDINAL_DOT__\t__GODE_CARDINAL_DOT__\nEnde",
            "__GODE_CARDINAL_DOT__\t__GODE_CARDINAL_DOT__\nEnde",
        ),
        (
            "Kapitel 2. __GODE_CARDINAL_DOT__ Kapitel 3. lesen",
            "Kapitel zwei. __GODE_CARDINAL_DOT__ Kapitel drei. lesen",
        ),
        ("Kapitel 2. lesen, Seite 4. Danach.", "Kapitel zwei. lesen, Seite vier. Danach."),
        ("Lfd. Nr. 2. und Gleis Nr. 4.", "laufende Nummer zwei. und Gleis Nummer vier."),
    ],
)
def test_cardinal_labels_preserve_literal_marker_text(text: str, expected: str) -> None:
    assert normalize_german_text(text) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("1.234,56 EUR", "eintausendzweihundertvierunddreißig Euro sechsundfünfzig"),
        ("1.234 EUR", "eintausendzweihundertvierunddreißig Euro"),
        ("234,56 EUR", "zweihundertvierunddreißig Euro sechsundfünfzig"),
        ("-1.234,05 EUR", "minus eintausendzweihundertvierunddreißig Euro fünf"),
        ("-1 EUR", "minus ein Euro"),
        ("1.05 EUR", "ein Euro fünf"),
        ("1.23,45 EUR", "1.23,45 Euro"),
        ("1.2.2024 EUR", "1.2.2024 Euro"),
        ("1.2.2024,56 EUR", "1.2.2024,56 Euro"),
        ("1..234,56 EUR", "1..234,56 Euro"),
    ],
)
def test_euros_preserve_the_complete_amount(text: str, expected: str) -> None:
    assert normalize_german_text(text) == expected


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("1", "eine Stunde"),
        ("-1", "minus eine Stunde"),
        ("1,00", "eins komma null null Stunde"),
        ("-1.00", "minus eins komma null null Stunde"),
        (f"1,{'0' * 18}1", f"eins komma {'null ' * 18}eins Stunden"),
    ],
)
def test_unit_inflection_uses_exact_quantity(raw: str, expected: str) -> None:
    assert normalize_german_text(f"{raw} Std.") == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("1.234,5 kg", "eintausendzweihundertvierunddreißig komma fünf Kilogramm"),
        ("-1.234,5 kg", "minus eintausendzweihundertvierunddreißig komma fünf Kilogramm"),
        ("1.000 °C", "eintausend Grad Celsius"),
        ("1.000°", "eintausend Grad"),
        ("1.000.000 g", "1000000 Gramm"),
        ("1,5 kg", "eins komma fünf Kilogramm"),
        ("12.45 kg", "zwölf komma vier fünf Kilogramm"),
        ("0.125 kg", "null komma eins zwei fünf Kilogramm"),
        ("-1.5 °C", "minus eins komma fünf Grad Celsius"),
        ("1.23,5 kg", "1.23,5 kg"),
        ("1,23.45°", "1,23.45°"),
        ("1.2.2024,5 °C", "1.2.2024,5 °C"),
    ],
)
def test_physical_quantities_preserve_grouping(text: str, expected: str) -> None:
    assert normalize_german_text(text) == expected


def test_grouped_quantity_digit_budget() -> None:
    # Dots do not count against the budget, but every digit does.
    at_limit = "1" + ".234" * 21
    over_limit = "12" + ".345" * 21
    assert normalize_german_text(f"{at_limit} kg") == f"{at_limit.replace('.', '')} Kilogramm"
    assert normalize_german_text(f"{over_limit} kg") == f"{over_limit} kg"


@pytest.mark.parametrize(
    ("quantity", "expected"),
    [
        ("5 °C", "minus fünf Grad Celsius"),
        ("5°", "minus fünf Grad"),
        ("1 Std.", "minus eine Stunde"),
        ("1,05 EUR", "minus ein Euro fünf"),
        ("1.234,5 kg", "minus eintausendzweihundertvierunddreißig komma fünf Kilogramm"),
        ("1.234,05 EUR", "minus eintausendzweihundertvierunddreißig Euro fünf"),
        (f"{'0' * 63}1 kg", "minus ein Kilogramm"),
    ],
)
def test_unicode_minus_matches_ascii_for_admitted_quantities(quantity: str, expected: str) -> None:
    assert normalize_german_text(f"-{quantity}") == expected
    assert normalize_german_text(f"−{quantity}") == expected


@pytest.mark.parametrize(
    ("suffix", "expected_suffix"), [("kg", "kg"), ("°C", "°C"), ("EUR", "Euro")]
)
def test_unicode_minus_on_oversized_quantities_remains_literal(
    suffix: str, expected_suffix: str
) -> None:
    raw = "12" + ".345" * 21
    assert normalize_german_text(f"−{raw} {suffix}") == f"−{raw} {expected_suffix}"


def test_unicode_minus_outside_admitted_quantities_remains_literal() -> None:
    text = "Nord-Süd − Südost bei −5 und −1.23,5 kg"
    assert normalize_german_text(text) == text


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        # Another case is another meaning.
        ("Das 5G-Netz und 4G.", "Das 5G-Netz und 4G."),
        ("100M Nutzer", "100M Nutzer"),
        ("50 MA im Team", "50 MA im Team"),
        ("Im Jahr 500 v. Chr. gebaut", "Im Jahr 500 v. Chr. gebaut"),
        # The units themselves, also in the usual sloppy spellings.
        ("5 g und 100 m", "fünf Gramm und einhundert Meter"),
        ("5 KG, 10 KM, 2 ghz", "fünf Kilogramm, zehn Kilometer, zwei Gigahertz"),
        ("230 V, 12v und 60w", "zweihundertdreißig Volt, zwölf Volt und sechzig Watt"),
        ("Die Batterie liefert 12v.", "Die Batterie liefert zwölf Volt."),
        ("5 mHz und 5 mhz", "5 mHz und fünf Megahertz"),
        ("500 mA, 20 min.", "fünfhundert Milliampere, zwanzig Minuten"),
        ("Er fuhr 100 km/h.", "Er fuhr einhundert Kilometer pro Stunde."),
        ("1 km/h, 3 km", "ein Kilometer pro Stunde, drei Kilometer"),
        ("80 m² und 1 m2", "achtzig Quadratmeter und ein Quadratmeter"),
        ("11 kW, 2 l, 5 mg", "elf Kilowatt, zwei Liter, fünf Milligramm"),
        # Calendar week, size and carat.
        ("2 KW Urlaub, 5 L, 0,5 ct", "2 KW Urlaub, 5 L, 0 Komma 5 ct"),
        # Millions and billions.
        ("1 Mio. Euro", "eine Million Euro"),
        ("1 Mrd. Dollar", "eine Milliarde Dollar"),
        ("-1 mio. Euro", "minus eine Million Euro"),
        ("1,0 Mio. Euro", "eins komma null Millionen Euro"),
        ("(1 Mio.) und „1 Mrd.“", "(eine Million) und „eine Milliarde“"),
        ("Das 1 Mio.-Euro-Projekt", "Das 1 Millionen-Euro-Projekt"),
        ("2 Mio. Euro", "zwei Millionen Euro"),
        ("1,5 Mrd. Euro", "eins komma fünf Milliarden Euro"),
        # Only a page number makes "S." a page.
        ("In 9,58 s. gelaufen", "In 9 Komma 5 8 s. gelaufen"),
        ("die U.S. Army", "die U.S. Army"),
        ("siehe S. 12.", "siehe Seite zwölf."),
        ("(S. 5 f.)", "(Seite 5 f.)"),
    ],
)
def test_units_and_abbreviations_keep_their_meaning(text: str, expected: str) -> None:
    assert normalize_german_text(text) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("10 m/s", "zehn Meter pro Sekunde"),
        ("1 m/s", "ein Meter pro Sekunde"),
        ("Der Wind weht mit 1,5 m/s.", "Der Wind weht mit eins komma fünf Meter pro Sekunde."),
        ("9,81 m/s²", "neun komma acht eins Meter pro Quadratsekunde"),
        ("5 m/s2 und 5 m/s^2", " und ".join(["fünf Meter pro Quadratsekunde"] * 2)),
        (
            "100 KM/H, 100 km/h-Grenze",
            "einhundert Kilometer pro Stunde, einhundert Kilometer pro Stunde-Grenze",
        ),
        ("3 mm/h", "drei Millimeter pro Stunde"),
        ("5 Min./km", "fünf Minuten pro Kilometer"),
        ("(100 kWh/a)", "(einhundert Kilowattstunden pro Jahr)"),
        ("100 kWh/Jahr", "einhundert Kilowattstunden pro Jahr"),
        ("100 kWh/m²", "einhundert Kilowattstunden pro Quadratmeter"),
        ("100 kWh/(m²a)", "einhundert Kilowattstunden pro Quadratmeter und Jahr"),
        ("(100 kWh/m²a)", "(einhundert Kilowattstunden pro Quadratmeter und Jahr)"),
        ("0,2 W/(m²K)", "null komma zwei Watt pro Quadratmeter und Kelvin"),
        ("15 kWh/100 km", "fünfzehn Kilowattstunden pro einhundert Kilometer"),
        ("120 g/km, 5 g/m³", "einhundertzwanzig Gramm pro Kilometer, fünf Gramm pro Kubikmeter"),
        ("10 g/l und 10 g/L", "zehn Gramm pro Liter und zehn Gramm pro Liter"),
        ("5 m³/h und 5 m3/h", "fünf Kubikmeter pro Stunde und fünf Kubikmeter pro Stunde"),
        ("2 Mio./Jahr", "zwei Millionen pro Jahr"),
        ("5,5 l/100 km", "fünf komma fünf Liter pro einhundert Kilometer"),
        ("10 mg/l", "zehn Milligramm pro Liter"),
        ("50 Mbit/s, 1 MBit/s", "fünfzig Megabit pro Sekunde, ein Megabit pro Sekunde"),
        ("5 m/sec", "fünf Meter pro Sekunde"),
        ("30 ct/kWh", "dreißig Cent pro Kilowattstunde"),
        ("0,30 EUR/kWh", "null Euro dreißig pro Kilowattstunde"),
        ("0,299 EUR/kWh", "null komma zwei neun neun Euro pro Kilowattstunde"),
        ("10 EUR/kWh, 10 eur/Monat", "zehn Euro pro Kilowattstunde, zehn Euro pro Monat"),
        ("-30 °C/min", "minus dreißig Grad Celsius pro Minute"),
        ("120 g CO2/km", "einhundertzwanzig Gramm CO2 pro Kilometer"),
        ("400 g CO₂/kWh", "vierhundert Gramm CO₂ pro Kilowattstunde"),
        # Spaces around the slash, before an unmistakable divisor only.
        ("Wind: 10 m / s.", "Wind: zehn Meter pro Sekunde."),
        ("9,81 m / s²", "neun komma acht eins Meter pro Quadratsekunde"),
        ("Mit 50 km / h. Danach 30.", "Mit fünfzig Kilometer pro Stunde. Danach dreißig."),
        ("0,30 EUR / kWh", "null Euro dreißig pro Kilowattstunde"),
        ("10 m / s. Abb. 3", "zehn Meter / s. Abbildung 3"),
        ("5 km / min. 30 Minuten", "fünf Kilometer / min. 30 Minuten"),
        ("Abstand 10 m / s. § 5", "Abstand zehn Meter / s. § 5"),
        ("b 10 m / h 5 m", "b zehn Meter / h fünf Meter"),
        ("b 2 m / h 80 cm", "b zwei Meter / h achtzig Zentimeter"),
        ("8 °C / min -2 °C", "acht Grad Celsius / min minus zwei Grad Celsius"),
        ("8 °C / min −2 °C", "acht Grad Celsius / min minus zwei Grad Celsius"),
        ("80 kg / m", "achtzig Kilogramm / m"),
        ("50 l / 100 km", "fünfzig Liter / einhundert Kilometer"),
        # A slash that divides nothing is not "pro".
        ("230 V/50 Hz", "zweihundertdreißig Volt/fünfzig Hertz"),
        ("50 km/100 km", "fünfzig Kilometer/einhundert Kilometer"),
        ("10 km/Tagestour", "zehn Kilometer/Tagestour"),
        ("5 m/s^3", "fünf Meter/s^3"),
        ("10 km / Tag 2", "zehn Kilometer / Tag 2"),
        ("10 EUR/M", "zehn Euro/M"),
        ("und/oder am Tag/Jahr", "und/oder am Tag/Jahr"),
        ("1.23,5 m/s", "1.23,5 m/s"),
    ],
)
def test_compound_units_are_read_as_per(text: str, expected: str) -> None:
    assert normalize_german_text(text) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("am 5. und 6. Mai", "am fünften und sechsten Mai"),
        ("vom 5. bis 6. Mai", "vom fünften bis sechsten Mai"),
        ("der 5. oder 6. Mai", "der fünfte oder sechste Mai"),
        ("vom 30. Mai bis 2. Juni", "vom dreißigsten Mai bis zweiten Juni"),
        (
            "vom 30. Mai 2024 bis 2. Juni",
            "vom dreißigsten Mai zweitausendvierundzwanzig bis zweiten Juni",
        ),
        ("5. und 6. Mai", "fünfter und sechster Mai"),
    ],
)
def test_second_date_is_inflected_like_the_first(text: str, expected: str) -> None:
    assert normalize_german_text(text) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("1.500 Menschen kamen.", "1500 Menschen kamen."),
        ("1.234.567 Zeilen", "1234567 Zeilen"),
        ("1,5 % mehr", "1 Komma 5 % mehr"),
        ("1.234,56 Punkte", "1234 Komma 5 6 Punkte"),
        ("-1,5 bis −2,5", "-1 Komma 5 bis -2 Komma 5"),
        ("Es waren 2.500. Danach mehr.", "Es waren zweitausendfünfhundert. Danach mehr."),
        ("Er kam auf 1,5. Danach nichts.", "Er kam auf 1 Komma fünf. Danach nichts."),
        ("Zum 1.500. Mal", "Zum eintausendfünfhundertsten Mal"),
        ("Python 3.14. Danach", "Python 3 Punkt vierzehn. Danach"),
        ("1,5-fach, 4,5GB, 1.500er", "1 Komma 5-fach, 4 Komma 5GB, 1500er"),
        # Two decimals of a currency are cents.
        ("3,50 Dollar, $3,50, CHF 12,50", "3,50 Dollar, $3,50, CHF 12,50"),
        ("3,50 US-Dollar", "3,50 US-Dollar"),
        # Groups with spaces belong together before a unit.
        ("50 000 Euro, 1 000 000 €", "fünfzigtausend Euro, 1000000 Euro"),
        (
            "250\u00a0000,50 € und 3 100 m",
            "zweihundertfünfzigtausend Euro fünfzig und dreitausendeinhundert Meter",
        ),
        ("Tel. 0221 123 456", "Tel. 0221 123 456"),
        ("1.234,56 $ und 1,5 $", "1234,56 $ und 1 Komma 5 $"),
        ("12,50 €", "zwölf Euro fünfzig"),
        ("1,50 Euro, 1 Euro", "ein Euro fünfzig, ein Euro"),
        ("0,30 €/kWh", "null Euro dreißig pro Kilowattstunde"),
        # Versions, addresses, lists and full dates are not one number.
        ("Version 3.14.2, 192.168.1.100", "Version 3.14.2, 192.168.1.100"),
        ("5,6,7 und v3.14", "5,6,7 und v3.14"),
        ("Am 24.12.1999 war es.", "Am 24.12.1999 war es."),
    ],
)
def test_plain_numbers_lose_their_separators(text: str, expected: str) -> None:
    assert normalize_german_text(text) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("5-10 °C", "5 bis zehn Grad Celsius"),
        ("-5–10 °C", "-5 bis zehn Grad Celsius"),
        ("20-30 % oder 20–30%", "20 bis 30 % oder 20 bis 30%"),
        ("1,5-2 Mio. Euro", "1 Komma 5 bis zwei Millionen Euro"),
        ("1-2 Std., 10-15 Minuten", "1 bis zwei Stunden, 10 bis 15 Minuten"),
        ("5-10 €", "5 bis zehn Euro"),
        ("8-10 Uhr", "8 bis 10 Uhr"),
        ("8.30-10.30 Uhr", "acht Uhr dreißig bis zehn Uhr dreißig"),
        ("18:00–20:00", "achtzehn Uhr bis zwanzig Uhr"),
        # Not a range, or none that a unit makes certain.
        ("2020-2024, 0221-123456", "2020-2024, 0221-123456"),
        ("2020-05-10 Uhr", "2020-05-10 Uhr"),
        ("Zimmer 5 - 10 Minuten entfernt", "Zimmer 5 - 10 Minuten entfernt"),
        ("Es stand 3-2 zur Pause.", "Es stand 3-2 zur Pause."),
    ],
)
def test_ranges_with_a_unit_are_read_with_bis(text: str, expected: str) -> None:
    assert normalize_german_text(text) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("(14:30 Uhr)", "(vierzehn Uhr dreißig)"),
        ("Um 18:00; (ab 20:00)", "Um achtzehn Uhr; (ab zwanzig Uhr)"),
        ("Einlass 18:30 h, 20.15 h", "Einlass achtzehn Uhr dreißig, zwanzig Uhr fünfzehn"),
        ("Von 9.30 bis 18.00 Uhr", "Von neun Uhr dreißig bis achtzehn Uhr"),
        (
            "Um 9.30, 11.00 und 14.30 Uhr",
            "Um neun Uhr dreißig, elf Uhr und vierzehn Uhr dreißig",
        ),
        (
            "9.30-12.00 und 14-18.30 Uhr",
            "neun Uhr dreißig bis zwölf Uhr und 14 bis achtzehn Uhr dreißig",
        ),
        # Scores, durations and impossible times.
        ("28:25 (14:12)", "28:25 (14:12)"),
        ("Dauer 2:05:30 h", "Dauer 2:05:30 h"),
        ("1:30 Std. und 3:45 Min. lang", "1:30 Stunden und 3:45 Minuten lang"),
        ("Es dauert 3:45 min. Danach Ruhe.", "Es dauert 3:45 Minuten. Danach Ruhe."),
        ("1:30-2 Stunden, 1:30-2 Std.", "1:30 bis 2 Stunden, 1:30 bis zwei Stunden"),
        ("Tempo 5:30-5:45 min/km", "Tempo 5:30 bis 5:45 Minuten pro Kilometer"),
        ("Von 18:00 bis 20:00 Uhr", "Von achtzehn Uhr bis zwanzig Uhr"),
        ("Tempo 5:30 min/km", "Tempo 5:30 Minuten pro Kilometer"),
        ("Maßstab 1:50 m, 1:10 l", "Maßstab 1:50 Meter, 1:10 Liter"),
        ("Am 3.10, 18.30 Uhr", "Am 3 Punkt 10, achtzehn Uhr dreißig"),
        ("In 45:30 oder 3:45 Minuten", "In 45:30 oder 3:45 Minuten"),
        ("Um 24.00 Uhr", "Um 24.00 Uhr"),
        ("Um 14.30 Uhr.", "Um vierzehn Uhr dreißig."),
        ("Um 14.75 Uhr.", "Um 14.75 Uhr."),
        ("Im 16:10-Format", "Im 16:10-Format"),
    ],
)
def test_clock_times_beside_other_characters(text: str, expected: str) -> None:
    assert normalize_german_text(text) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Der 1.5. ist frei.", "Der erste fünfte ist frei."),
        (
            "Dienstag, der 29.12.2026",
            "Dienstag, der neunundzwanzigste zwölfte zweitausendsechsundzwanzig",
        ),
        ("Am 29.12. war es.", "Am neunundzwanzigsten zwölften war es."),
    ],
)
def test_numeric_date_after_der_is_nominative(text: str, expected: str) -> None:
    assert normalize_german_text(text) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Es dauert 5 min. Dann ist es gut.", "Es dauert fünf Minuten. Dann ist es gut."),
        ("Es sind 3 Mio. Der Rest fehlt.", "Es sind drei Millionen. Der Rest fehlt."),
        ("Äpfel usw. Danach Birnen.", "Äpfel und so weiter. Danach Birnen."),
        ("Er steht am Hbf. Dort wartet sie.", "Er steht am Hauptbahnhof. Dort wartet sie."),
        ("Er kam am 3.4. Danach nichts.", "Er kam am dritten vierten. Danach nichts."),
        # The sentence goes on.
        ("3 Mio. Euro", "drei Millionen Euro"),
        ("z. B. Die Zeit", "zum Beispiel Die Zeit"),
        ("Hbf. Köln", "Hauptbahnhof Köln"),
    ],
)
def test_abbreviation_keeps_the_end_of_the_sentence(text: str, expected: str) -> None:
    assert normalize_german_text(text) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("2 h 30 min", "zwei Stunden dreißig Minuten"),
        ("Vor 1 h.", "Vor einer Stunde."),
        ("1 °C und -1 °C", "ein Grad Celsius und minus ein Grad Celsius"),
        ("bzw. vgl. evtl. inkl.", "beziehungsweise vergleiche eventuell inklusive"),
        ("max. 5 Tage", "maximal 5 Tage"),
        ("Er heißt Max. Sie auch.", "Er heißt Max. Sie auch."),
        ("In St. Pauli", "In Sankt Pauli"),
        ("Es sind 5 St. Pro Tisch", "Es sind 5 St. Pro Tisch"),
    ],
)
def test_common_units_and_abbreviations(text: str, expected: str) -> None:
    assert normalize_german_text(text) == expected
