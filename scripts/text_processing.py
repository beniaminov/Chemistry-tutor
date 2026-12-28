"""Text normalization, OCR cleanup and Russian lexical processing for local RAG."""

from __future__ import annotations

import re
from functools import lru_cache

try:  # pragma: no cover - optional dependency fallback is tested separately
    import pymorphy3
except ImportError:  # pragma: no cover
    pymorphy3 = None


TOKEN_RE = re.compile(r"[a-zа-яё0-9]+", re.IGNORECASE)
LETTER_RE = re.compile(r"[A-Za-zА-Яа-яЁё]")

STOPWORDS = frozenset(
    """
    а без более больше бы был была были было быть в вам вас ведь во вот все все
    всего всех вы где да даже для до его ее её если есть еще ещё же за здесь и
    из или им их к как какая какие каким каких какого какой когда ко которая
    которые который которых кто куда ли либо мне может можно мы на надо над не
    него нее неё нет ни них но ну о об однако он она они оно от очень по под
    после при про с самого свой со так такая такие такое таком такой там те
    тебя тем теперь то тогда того тоже той только том ты у уже чего чем чему
    что чтоб чтобы эта эти это этого этой этом этот эту я
    """.split()
)

# Cyrillic letters that OCR often substitutes for visually similar Latin letters
# inside chemical formulas.  They are only applied to formula-like tokens.
CYRILLIC_TO_LATIN = str.maketrans(
    {
        "А": "A",
        "В": "B",
        "С": "C",
        "Е": "E",
        "К": "K",
        "М": "M",
        "Н": "H",
        "О": "O",
        "Р": "P",
        "Т": "T",
        "Х": "X",
        "а": "A",
        "с": "C",
        "е": "E",
        "к": "K",
        "м": "M",
        "о": "O",
        "р": "P",
        "т": "T",
        "х": "X",
        "г": "r",
    }
)

# Latin letters visually identical to Cyrillic ones.  Used only to repair
# mixed-script OCR words in Russian prose (e.g. "coединений" -> "соединений").
LATIN_TO_CYRILLIC_HOMOGLYPHS = {
    "A": "А",
    "B": "В",
    "C": "С",
    "E": "Е",
    "H": "Н",
    "K": "К",
    "M": "М",
    "O": "О",
    "P": "Р",
    "T": "Т",
    "X": "Х",
    "Y": "У",
    "a": "а",
    "c": "с",
    "e": "е",
    "k": "к",
    "o": "о",
    "p": "р",
    "t": "т",
    "x": "х",
    "y": "у",
}

# Canonical formulas that occur in the grade-8 textbook and/or ontology.
# Used as a spell-checking dictionary for OCR-damaged formula tokens.
CANONICAL_FORMULAS = sorted(
    {
        "H2O",
        "H2O2",
        "H2S",
        "H2SO3",
        "H2SO4",
        "HNO2",
        "HNO3",
        "H2CO3",
        "H2SiO3",
        "H3PO4",
        "HCl",
        "HBr",
        "HF",
        "HI",
        "NaOH",
        "KOH",
        "Ca(OH)2",
        "Mg(OH)2",
        "Cu(OH)2",
        "Fe(OH)2",
        "Fe(OH)3",
        "Al(OH)3",
        "Ba(OH)2",
        "Zn(OH)2",
        "Mn(OH)2",
        "CaCO3",
        "Na2CO3",
        "K2CO3",
        "BaCO3",
        "NaHCO3",
        "Ca(HCO3)2",
        "CuOH",
        "Ca(ClO)2",
        "NaCl",
        "KCl",
        "CaCl2",
        "MgCl2",
        "CuCl2",
        "ZnCl2",
        "FeCl2",
        "FeCl3",
        "AlCl3",
        "BaCl2",
        "PbCl2",
        "NH4Cl",
        "AgCl",
        "CuSO4",
        "FeSO4",
        "Fe2(SO4)3",
        "ZnSO4",
        "Na2SO4",
        "K2SO4",
        "CaSO4",
        "MgSO4",
        "BaSO4",
        "PbSO4",
        "Ag2SO4",
        "Al2(SO4)3",
        "Na2SO3",
        "K2SO3",
        "CaSO3",
        "NaNO3",
        "KNO3",
        "AgNO3",
        "Ca(NO3)2",
        "Ba(NO3)2",
        "Cu(NO3)2",
        "Mg(NO3)2",
        "Fe(NO3)3",
        "Na3PO4",
        "K3PO4",
        "Ca3(PO4)2",
        "Na2SiO3",
        "K2SiO3",
        "CaSiO3",
        "Na2S",
        "K2S",
        "CaS",
        "FeS",
        "ZnS",
        "CuS",
        "Na2CrO4",
        "K2CrO4",
        "K2Cr2O7",
        "K2MnO4",
        "KClO4",
        "NaHSO4",
        "NaHSO3",
        "P2O5",
        "P2O3",
        "SO2",
        "SO3",
        "CO2",
        "CO",
        "NO",
        "NO2",
        "N2O",
        "N2O3",
        "N2O5",
        "CuO",
        "Cu2O",
        "FeO",
        "Fe2O3",
        "Fe3O4",
        "MgO",
        "CaO",
        "BaO",
        "Al2O3",
        "ZnO",
        "K2O",
        "Na2O",
        "SiO2",
        "MnO",
        "MnO2",
        "Mn2O7",
        "CrO",
        "Cr2O3",
        "CrO3",
        "PbO",
        "PbO2",
        "SnO",
        "SnO2",
        "Ag2O",
        "HgO",
        "Cl2O",
        "Cl2O7",
        "KMnO4",
        "KClO3",
        "O2",
        "H2",
        "N2",
        "Cl2",
        "F2",
        "Br2",
        "I2",
        "P",
        "C",
        "S",
        "Fe",
        "Cu",
        "Zn",
        "Na",
        "K",
        "Ca",
        "Mg",
        "Al",
        "Ag",
        "Au",
        "Pb",
        "Ba",
        "Hg",
        "Mn",
        "Cr",
        "Li",
        "Be",
        "B",
        "Si",
        "Sn",
        "Ni",
        "He",
        "Ne",
        "Ar",
        "NH3",
        "CH4",
        "C2H5OH",
        "CaO",
        "H2SO4",
        "H3PO4",
        "CaC2",
        "Al4C3",
    }
)
CANONICAL_FORMULA_KEYS = {f.upper(): f for f in CANONICAL_FORMULAS}


def _o2_sentence_fix(following: str, replacement: str) -> tuple[re.Pattern[str], str]:
    return (
        re.compile(rf"(^|[.!?]\s)O2\s+({following})\b"),
        rf"\1{replacement} \2",
    )


# Prose-level OCR distinctions that are safe only with explicit context.
# They repair Cyrillic prepositions/pronouns that OCR rendered as Latin
# formula symbols (P -> В/При, Ba -> Вы/Во, O2 -> Он/Она/Они/По, ...).
PROSE_TEXT_FIXES: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"(?<![A-Za-zА-Яа-яЁё0-9])P\s+этом\b"), "При этом"),
    (re.compile(r"(?<![A-Za-zА-Яа-яЁё0-9])P\s+письме\b"), "При письме"),
    (re.compile(r"(?<![A-Za-zА-Яа-яЁё0-9])P\s+температуре\b"), "При температуре"),
    (
        re.compile(r"(?<![A-Za-zА-Яа-яЁё0-9])P\s+активности\s+металлов\b"),
        "Ряд активности металлов",
    ),
    (
        re.compile(
            r"(?<![A-Za-zА-Яа-яЁё0-9])P\s+электроотрицательности\b"
        ),
        "По электроотрицательности",
    ),
    (
        re.compile(r"(?<![A-Za-zА-Яа-яЁё0-9])P\s+(?=[А-Яа-яЁё]+ии\b)"),
        "При ",
    ),
    (re.compile(r"(?<![A-Za-zА-Яа-яЁё0-9])P\s+(?=[А-Яа-яЁё])"), "В "),
    (
        re.compile(r"(?<![A-Za-zА-Яа-яЁё0-9])Ba\s+открыли\b"),
        "Вы открыли",
    ),
    (
        re.compile(
            r"(?<![A-Za-zА-Яа-яЁё0-9])Ba,\s*конечно,\s*заметили\b"
        ),
        "Вы, конечно, заметили",
    ),
    (re.compile(r"(?<![A-Za-zА-Яа-яЁё0-9])Ba\s+время\b"), "Во время"),
    (
        re.compile(r"(?<![A-Za-zА-Яа-яЁё0-9])Ba\s+приготовили\b"),
        "Вы приготовили",
    ),
    (
        re.compile(r"(?<![A-Za-zА-Яа-яЁё0-9])Ba\s+прочитали\b"),
        "Вы прочитали",
    ),
    (
        re.compile(r"(?<![A-Za-zА-Яа-яЁё0-9])Ba\s+известны\b"),
        "Вам известны",
    ),
    (
        re.compile(r"(находятся)\s+Ba\s+(периодической)"),
        r"\1 в \2",
    ),
    (
        re.compile(r"(?<![A-Za-zА-Яа-яЁё0-9])Ba\)\s+Ba,"),
        "в) Ba,",
    ),
    # Figure sub-labels such as "(рис. 61, 6)" use the letter "б", while
    # references such as "(рис. 6)" and "(табл. 6)" keep the digit 6.
    (re.compile(r"(рис\.\s*\d+,\s*)6(?=\))"), r"\1б"),
    # List markers after a semicolon/colon or at the start of a paragraph.
    (re.compile(r"(?m)(^|[;:]\s+)6\)(?=\s)"), r"\1б)"),
    (re.compile(r"\(6\)"), "(б)"),
    (re.compile(r"(?<![A-Za-zА-Яа-яЁё0-9])a\)"), "а)"),
    (re.compile(r"(?<![A-Za-zА-Яа-яЁё0-9])e\)"), "е)"),
    (re.compile(r"(?<![A-Za-zА-Яа-яЁё0-9])r\)"), "г)"),
    # OCR rendered Roman numerals in valence names with Cyrillic lookalikes
    # or exclamation marks (e.g. "меди(!)" = меди(II), "углерода(ТУ)" = (IV)).
    (re.compile(r"вверх\s+\(Т\)"), "вверх (↑)"),
    (
        re.compile(r"оксид меди\(!\)\s+\(минерал куприт\)"),
        "оксид меди(I) (минерал куприт)",
    ),
    (re.compile(r"железа\(!\)(?=\s+Ее\(ОН\)з)"), "железа(III)"),
    (re.compile(r"\(!\)"), "(II)"),
    (re.compile(r"\(Т\)"), "(I)"),
    (re.compile(r"\(ПТ\)"), "(III)"),
    (re.compile(r"\(П\)"), "(II)"),
    (re.compile(r"\(ТУ\)"), "(IV)"),
    (re.compile(r"\(У\)"), "(V)"),
    (re.compile(r"\(Ш\)"), "(III)"),
    (re.compile(r"\(Ги Il\)"), "(I и II)"),
    (re.compile(r"(?<![A-Za-zА-Яа-яЁё0-9])Il(?![A-Za-zА-Яа-яЁё0-9])"), "II"),
    (re.compile(r"Iu II"), "I и II"),
    (re.compile(r"иод\s+Io\b"), "иод I2"),
    # Mixed-script OCR words in headings and prose.
    (re.compile(r"химической\s+CBASH\b"), "химической связи"),
    (re.compile(r"химическая\s+CBASb\b"), "химическая связь"),
    (re.compile(r"(бром,\s*)Hog(,\s*астат)"), r"\1иод\2"),
    (re.compile(r"ВОССТАНОВление"), "Восстановление"),
    (re.compile(r"водорода\s+—\s+Но\b"), "водорода — H2"),
    (re.compile(r"водорода\s+Но\b"), "водорода H2"),
    (re.compile(r"формулы которых\s+Ho\b"), "формулы которых H2"),
    (re.compile(r"2H\s*\+\s*2[еe]\s*[—–-]\s*Ho\b"), "2H + 2e — H2"),
    (
        re.compile(r"P2O5\s*\+\s*Но\s*[>—–-]\s*H3PO4"),
        "P2O5 + 3H2O = 2H3PO4",
    ),
    (
        re.compile(r"([+=]\s*)(?:Ho|Но)(?![A-Za-zА-Яа-яЁё])"),
        r"\1H2",
    ),
    (
        re.compile(r"(?<![A-Za-zА-Яа-яЁё0-9])K2O\s+этот\s+учёный\?"),
        "Кто этот учёный?",
    ),
    (
        re.compile(
            r"(перманганате\s+калия\s+)K2O\.?,?\s*xopolio\s+известном"
        ),
        r"\1KMnO4, хорошо известном",
    ),
    (
        re.compile(r"(перманганате\s+калия\s+)K2O\b"),
        r"\1KMnO4",
    ),
    (
        re.compile(r"МАССОВАЯ\s+O2\s+РАСТВОР[ЕЁ]ННОГО"),
        "МАССОВАЯ ДОЛЯ РАСТВОРЁННОГО",
    ),
    (
        re.compile(r"МАССОВОЙ\s+O2\s+РАСТВОР[ЕЁ]ННОГО"),
        "МАССОВОЙ ДОЛЕЙ РАСТВОРЁННОГО",
    ),
    (re.compile(r"(?<![A-Za-zА-Яа-яЁё0-9])O2\s+ТЕМЕ\b"), "ПО ТЕМЕ"),
    (re.compile(r"(?<![A-Za-zА-Яа-яЁё0-9])O2\s+газу\b"), "по газу"),
    *[
        _o2_sentence_fix(following, replacement)
        for following, replacement in (
            ("уравнению", "По"),
            ("окончании", "По"),
            ("приведённому", "По"),
            ("тепловому", "По"),
            ("известной", "По"),
            ("внешним", "По"),
            ("элементному", "По"),
            ("составу", "По"),
            ("мере", "По"),
            ("результатам", "По"),
            ("растворимости", "По"),
            ("завершении", "По"),
            ("Резерфорду", "По"),
            ("этом", "При"),
            ("таким", "Под"),
            ("атома", "Оба"),
            ("сих", "До"),
            ("всех", "О"),
            ("в Париже", "Он"),
            ("является", "Он"),
            ("входит", "Он"),
            ("умел", "Он"),
            ("был", "Он"),
            ("выписал", "Он"),
            ("необходим", "Он"),
            ("значительно", "Он"),
            ("не имеет", "Он"),
            ("состоит", "Он"),
            ("участвует", "Он"),
            ("эффективное", "Он"),
            ("показывает", "Она"),
            ("несёт", "Она"),
            ("реагирует", "Она"),
            ("образует", "Она"),
            ("настолько", "Она"),
            ("характеризует", "Оно"),
            ("равно", "Оно"),
            ("объединяет", "Оно"),
            ("не имеют", "Они"),
            ("характерны", "Они"),
            ("образуют", "Они"),
            ("отражают", "Они"),
            ("характеризуются", "Они"),
            ("представляют", "Они"),
            ("предвосхитили", "Они"),
            ("позволяют", "Они"),
        )
    ],
    (re.compile(r"киспороде"), "кислороде"),
    (re.compile(r"оснбвн"), "основн"),
    (re.compile(r"xenesa"), "железа"),
    (re.compile(r"xpoma"), "хрома"),
    (re.compile(r"xopolio"), "хорошо"),
    (re.compile(r"наптей"), "нашей"),
    (re.compile(r"вхоgat"), "входят"),
    (re.compile(r"кажforo"), "каждого"),
    (re.compile(r"варианll"), "вариант"),
    (re.compile(r"поie\s+лучить"), "получить"),
]


def _fix_mixed_script_word(match: re.Match[str]) -> str:
    token = match.group(0)
    if not (re.search(r"[А-Яа-яЁё]", token) and re.search(r"[A-Za-z]", token)):
        return token
    lower_cyrillic = len(re.findall(r"[а-яё]", token))
    if not (lower_cyrillic >= 2 or (token.isupper() and len(token) >= 4)):
        return token
    latin_letters = [char for char in token if char.isascii() and char.isalpha()]
    if not latin_letters or any(
        char not in LATIN_TO_CYRILLIC_HOMOGLYPHS for char in latin_letters
    ):
        return token
    return token.translate(str.maketrans(LATIN_TO_CYRILLIC_HOMOGLYPHS))


def fix_mixed_script_words(text: str) -> str:
    """Repair Russian words where OCR mixed Latin homoglyphs into Cyrillic."""
    return re.sub(r"[A-Za-zА-Яа-яЁё]+", _fix_mixed_script_word, text)


def apply_prose_ocr_fixes(text: str) -> str:
    value = fix_mixed_script_words(text)
    for pattern, replacement in PROSE_TEXT_FIXES:
        value = pattern.sub(replacement, value)
    return value


# Targeted corrections for recurring OCR errors in the scanned textbook.
# These are deliberately explicit and reviewable; they only touch formula
# notation, not arbitrary prose.
FORMULA_TEXT_FIXES: list[tuple[re.Pattern[str], str]] = [
    # Equations / formulas with reliably observed OCR variants on key pages.
    (re.compile(r"2\s*H[,.]\s*0\s*=\s*O\.?T\s*\+\s*2\s*H[,.]\s*0"), "2H2O2 = O2↑ + 2H2O"),
    # Page 73: combustion of hydrogen; OCR reads H2 as H» and H2O as H,0.
    (
        re.compile(
            r"2\s*H[»›]\s*\+\s*O[2gОо]\s*=\s*2\s*H[,.]?\s*[0ОO](?![A-Za-zА-Яа-яЁё0-9])"
        ),
        "2H2 + O2 = 2H2O",
    ),
    (
        re.compile(
            r"(?<![A-Za-zА-Яа-яЁё0-9])(?:Hy,|H2|Н2)\s*\+\s*S\s*=\s*HST"
            r"(?![A-Za-zА-Яа-яЁё0-9])"
        ),
        "H2 + S = H2S↑",
    ),
    (re.compile(r"Zn\s*\+\s*2\s*[НH]С[1l]\s*=\s*ZnC[l1]y\s*\+\s*Ho?T"), "Zn + 2HCl = ZnCl2 + H2↑"),
    (re.compile(r"P20;?\s*\+\s*З?3?\s*[НH]2[ОO]\s*=\s*2\s*[HН]3[PР]0[,;]?4"), "P2O5 + 3H2O = 2H3PO4"),
    (re.compile(r"CaO\s*\+\s*[HН]2?[,.]?\s*[0ОO]\s*=\s*Ca\(OH\)2?"), "CaO + H2O = Ca(OH)2"),
    (re.compile(r"Zn\s*\+\s*2\s*[НH]С1\s*=\s*ZnCl2\s*\+\s*[HН]2"), "Zn + 2HCl = ZnCl2 + H2↑"),
    (re.compile(r"Н25О4|Н2504|H2S04|H,S04|H»SO4|H2SO,|Н25Од|H2SOд"), "H2SO4"),
    (re.compile(r"Н25Оз|Н2\$Оз|Н2\$03|H2S03|H2SO3"), "H2SO3"),
    (re.compile(r"НзРО4|Н3РО4|HsPO4|H3P0,?4|НзРОд"), "H3PO4"),
    (re.compile(r"НМО\.|НМО,?3|HNO3"), "HNO3"),
    (re.compile(r"HNO,|HNO2"), "HNO2"),
    (re.compile(r"Н›СО3|Н2СОз|H2C03|Н2С03"), "H2CO3"),
    (re.compile(r"Н25103|H2Si03|H2SiО3|H2Si03"), "H2SiO3"),
    (re.compile(r"Н2\$|H2S(?![A-Za-zА-Яа-яЁё0-9])"), "H2S"),
    (re.compile(r"СаСОз|CaCO3"), "CaCO3"),
    (re.compile(r"NaCl|МаСl|NaCl"), "NaCl"),
    # OCR often reads NaOH with Cyrillic look-alike letters (e.g. "МаОН").
    (
        re.compile(
            r"(?<![A-Za-zА-Яа-яЁё])"
            r"(?:[МM][аa]|[NН][аaА]|[Nn][аa])[ОO0][НH]"
            r"(?![A-Za-zА-Яа-яЁё])"
        ),
        "NaOH",
    ),
    (re.compile(r"P20;?|P20[5;]|Р2О5|P2O5"), "P2O5"),
    (re.compile(r"CugO|Cu20|Cu2O"), "Cu2O"),
    (re.compile(r"K›O|K20|K2O"), "K2O"),
    (re.compile(r"А]15О3з?|Al2O3|Al203|Al15O3"), "Al2O3"),
    (re.compile(r"Ке›Оз|Fe203|Fe2O3"), "Fe2O3"),
    (re.compile(r"2Ма\s*\+\s*2\s*[НH]2[ОO]\s*=\s*2NaOH\s*\+\s*Ho?t"), "2Na + 2H2O = 2NaOH + H2↑"),
    (re.compile(r"CuSO,|CuSO4"), "CuSO4"),
    (re.compile(r"FeSO,|FeSO4"), "FeSO4"),
    (re.compile(r"ZnCly|ZnCl2"), "ZnCl2"),
    (re.compile(r"2H,0(?=\s*=)"), "2H2O"),
    (re.compile(r"O\.T|O2↑|02T"), "O2↑"),
    (re.compile(r"HoT|H2↑"), "H2↑"),
    (re.compile(r"ЗН2О|3H2O"), "3H2O"),
    (re.compile(r"(?<![A-Za-zА-Яа-яЁё0-9])Н2О(?![A-Za-zА-Яа-яЁё0-9])"), "H2O"),
    (re.compile(r"(?<![A-Za-zА-Яа-яЁё0-9])Н2О2(?![A-Za-zА-Яа-яЁё0-9])"), "H2O2"),
    (re.compile(r"(?<![A-Za-zА-Яа-яЁё0-9])СО2(?![A-Za-zА-Яа-яЁё0-9])"), "CO2"),
    (re.compile(r"(?<![A-Za-zА-Яа-яЁё0-9])СО(?![A-Za-zА-Яа-яЁё0-9])"), "CO"),
    # Water and hydrogen OCR variants: H,0 / H,O / H20 / Н>О / Н>.
    (re.compile(r"(?<![A-Za-zА-Яа-яЁё0-9])2H[,.]0(?![A-Za-zА-Яа-яЁё0-9])"), "2H2O"),
    (re.compile(r"(?<![A-Za-zА-Яа-яЁё0-9,])H[,.]0(?![A-Za-zА-Яа-яЁё0-9])"), "H2O"),
    (re.compile(r"(?<![A-Za-zА-Яа-яЁё0-9,])H[,.]O(?![A-Za-zА-Яа-яЁё0-9])"), "H2O"),
    (re.compile(r"(?<![A-Za-zА-Яа-яЁё0-9,])H[,.]О(?![A-Za-zА-Яа-яЁё0-9])"), "H2O"),
    (re.compile(r"(?<![A-Za-zА-Яа-яЁё0-9])H20(?![A-Za-zА-Яа-яЁё0-9])"), "H2O"),
    (re.compile(r"(?<![A-Za-zА-Яа-яЁё0-9])Н>О(?![A-Za-zА-Яа-яЁё0-9])"), "H2O"),
    (re.compile(r"(?<![A-Za-zА-Яа-яЁё0-9])Н>(?![A-Za-zА-Яа-яЁё0-9])"), "H2"),
    (re.compile(r"(?<![A-Za-zА-Яа-яЁё0-9])Hp(?![A-Za-zА-Яа-яЁё0-9])"), "H2"),
    (re.compile(r"водород\s+—\s+Но\b"), "водород — H2"),
    (re.compile(r"вода\s+—\s+НО\b"), "вода — H2O"),
    # Acids.
    (
        re.compile(
            r"(?<![A-Za-zА-Яа-яЁё0-9])"
            r"(?:H[,.]?S[ОO0][,.]?4|H2SО4|Н[,.]?[25][S5][ОO0][,.]?4|Н25Од"
            r"|H[eo]SO4)"
            r"(?![A-Za-zА-Яа-яЁё0-9])"
        ),
        "H2SO4",
    ),
    (
        re.compile(
            r"(?<![A-Za-zА-Яа-яЁё0-9])"
            r"(?:Н[з3]РО[4д]|НЗРО4|H3P[ОO0][,.]?4|H3PO,4|Н>РО4)"
            r"(?![A-Za-zА-Яа-яЁё0-9])"
        ),
        "H3PO4",
    ),
    (
        re.compile(
            r"(?<![A-Za-zА-Яа-яЁё0-9])"
            r"(?:Н2С[ОO0][з3]|H2C[ОO0]3|H2CO[з3]|Н›СО[з3])"
            r"(?![A-Za-zА-Яа-яЁё0-9])"
        ),
        "H2CO3",
    ),
    (
        re.compile(
            r"(?<![A-Za-zА-Яа-яЁё0-9])"
            r"(?:H2Si[ОO0][з3]|H2Si03|Н25103|Н2SiO[з3]|H,Si03)"
            r"(?![A-Za-zА-Яа-яЁё0-9])"
        ),
        "H2SiO3",
    ),
    # Oxides and bases.
    (
        re.compile(
            r"(?<![A-Za-zА-Яа-яЁё0-9])"
            r"(?:Na[,.]?2?[ОO0]|Ма[,.]?2?[ОO0]|Na2O)"
            r"(?![A-Za-zА-Яа-яЁё0-9])"
        ),
        "Na2O",
    ),
    (
        re.compile(
            r"(?<![A-Za-zА-Яа-яЁё0-9])"
            r"(?:А\]5О[з3]|А\|5О[з3]|А15О[з3]|А1503|Al203|Al15O3|Al2[ОO]3|Аl2O3)"
            r"(?![A-Za-zА-Яа-яЁё0-9])"
        ),
        "Al2O3",
    ),
    (
        re.compile(
            r"(?<![A-Za-zА-Яа-яЁё0-9])"
            r"(?:Ее2[ОO0][з3]|Ее20О[з3]|Ре2[ОO0][з3]|Fe203|Fe2[ОO]3|Ке›О[з3])"
            r"(?![A-Za-zА-Яа-яЁё0-9])"
        ),
        "Fe2O3",
    ),
    (re.compile(r"(?<![A-Za-zА-Яа-яЁё0-9])Fe304(?![A-Za-zА-Яа-яЁё0-9])"), "Fe3O4"),
    (
        re.compile(
            r"(?<![A-Za-zА-Яа-яЁё0-9])"
            r"(?:Сг2[ОO0][з3]|Cr203|Cr2[ОO]3|Сг20з)"
            r"(?![A-Za-zА-Яа-яЁё0-9])"
        ),
        "Cr2O3",
    ),
    (re.compile(r"(?<![A-Za-zА-Яа-яЁё0-9])РЬО[2з](?![A-Za-zА-Яа-яЁё0-9])"), "PbO2"),
    (re.compile(r"(?<![A-Za-zА-Яа-яЁё0-9])Р2ОБ(?![A-Za-zА-Яа-яЁё0-9])"), "P2O5"),
    (re.compile(r"H2SiO3\s*=\s*8102"), "H2SiO3 = SiO2"),
    (
        re.compile(
            r"(?<![A-Za-zА-Яа-яЁё0-9])"
            r"(?:NagCO[з3g]?|NasCO[з3s]?|Ма[>2]?CO[з3g]?|Ма2СО[з3]|Na2CO[з3]?)"
            r"(?![A-Za-zА-Яа-яЁё0-9])"
        ),
        "Na2CO3",
    ),
    (
        re.compile(r"(?<![A-Za-zА-Яа-яЁё0-9])[CС]aa?\(PO,?4\)[o0]?l?(?![A-Za-zА-Яа-яЁё0-9])"),
        "Ca3(PO4)2",
    ),
    (
        re.compile(r"(?<![A-Za-zА-Яа-яЁё0-9])(?:Alo|Al2)\(SO4\)3(?![A-Za-zА-Яа-яЁё0-9])"),
        "Al2(SO4)3",
    ),
    (
        re.compile(
            r"(?<![A-Za-zА-Яа-яЁё0-9])"
            r"(?:Fe|Ее|Ре)\([OО][HН]\)(?:3|[зs]|²)"
            r"(?![A-Za-zА-Яа-яЁё0-9])"
        ),
        "Fe(OH)3",
    ),
    (
        re.compile(
            r"(?<![A-Za-zА-Яа-яЁё0-9])"
            r"(?:Fe|Ее|Ре)\([OО][HН]\)(?:2|[,.»>])?"
            r"(?![A-Za-zА-Яа-яЁё0-9])"
        ),
        "Fe(OH)2",
    ),
    (
        re.compile(
            r"(?<![A-Za-zА-Яа-яЁё0-9])"
            r"(?:Ca|Са)\([OО][HН]\)(?:2|[,.»>])?"
            r"(?![A-Za-zА-Яа-яЁё0-9])"
        ),
        "Ca(OH)2",
    ),
    (
        re.compile(
            r"(?<![A-Za-zА-Яа-яЁё0-9])"
            r"(?:Cu|Си)\([QОO][HН]\)(?:2|[»>5.]?)"
            r"(?![A-Za-zА-Яа-яЁё0-9])"
        ),
        "Cu(OH)2",
    ),
    (
        re.compile(r"(?<![A-Za-zА-Яа-яЁё0-9])Сион(?![A-Za-zА-Яа-яЁё0-9])"),
        "CuOH",
    ),
    (
        re.compile(
            r"(?<![A-Za-zА-Яа-яЁё0-9])"
            r"(?:Ba|Ва)\([OО][HН]\)(?:2|[,.»>])?"
            r"(?![A-Za-zА-Яа-яЁё0-9])"
        ),
        "Ba(OH)2",
    ),
    (
        re.compile(
            r"(?<![A-Za-zА-Яа-яЁё0-9])"
            r"Mg\([OО][HН]\)(?:2|[,.»>])?"
            r"(?![A-Za-zА-Яа-яЁё0-9])"
        ),
        "Mg(OH)2",
    ),
    (
        re.compile(r"(?<![A-Za-zА-Яа-яЁё0-9])Си20(?![A-Za-zА-Яа-яЁё0-9])"),
        "Cu2O",
    ),
    (
        re.compile(
            r"(?<![A-Za-zА-Яа-яЁё0-9])(?:NaHCO[зs]|МаНCO[-)]?)"
            r"(?![A-Za-zА-Яа-яЁё0-9])"
        ),
        "NaHCO3",
    ),
    (
        re.compile(r"(?<![A-Za-zА-Яа-яЁё0-9])Na2Si03(?![A-Za-zА-Яа-яЁё0-9])"),
        "Na2SiO3",
    ),
    (
        re.compile(
            r"(?<![A-Za-zА-Яа-яЁё0-9])Na\s*,?\s*SiO3(?![A-Za-zА-Яа-яЁё0-9])"
        ),
        "Na2SiO3",
    ),
    (
        re.compile(r"(?<![A-Za-zА-Яа-яЁё0-9])Ма25(?![A-Za-zА-Яа-яЁё0-9])"),
        "Na2S",
    ),
    (
        re.compile(r"(?<![A-Za-zА-Яа-яЁё0-9])МпО2(?![A-Za-zА-Яа-яЁё0-9])"),
        "MnO2",
    ),
    (
        re.compile(r"(?<![A-Za-zА-Яа-яЁё0-9])KeSO4(?![A-Za-zА-Яа-яЁё0-9])"),
        "K2SO4",
    ),
    (
        re.compile(r"(?<![A-Za-zА-Яа-яЁё0-9])(?:KMn[O0Q][,.]?)(?![A-Za-zА-Яа-яЁё0-9])"),
        "KMnO4",
    ),
    (
        re.compile(r"(?<![A-Za-zА-Яа-яЁё0-9])KClO,(?![A-Za-zА-Яа-яЁё0-9])"),
        "KClO3",
    ),
    (
        re.compile(
            r"(?<![KК])(?<![KК]\s)MnO,(?![A-Za-zА-Яа-яЁё0-9])"
        ),
        "MnO2",
    ),
    (
        re.compile(
            r"(?<![A-Za-zА-Яа-яЁё0-9])"
            r"(?:COp|CO[›»>]|COs)(?![A-Za-zА-Яа-яЁё0-9])"
        ),
        "CO2",
    ),
    (re.compile(r"У\(CO\.\)"), "У(CO2)"),
    (re.compile(r"CO,\s*\+\s*Ca\(OH\)2"), "CO2 + Ca(OH)2"),
    (
        re.compile(r"(?<![A-Za-zА-Яа-яЁё0-9])МН[3Зз](?![A-Za-zА-Яа-яЁё0-9])"),
        "NH3",
    ),
    (
        re.compile(r"(?<![A-Za-zА-Яа-яЁё0-9])NHs(?![A-Za-zА-Яа-яЁё0-9])"),
        "NH3",
    ),
    (
        re.compile(
            r"(?<![A-Za-zА-Яа-яЁё0-9])"
            r"(?:BaCl[o,y,]|ВаСl[o,]?)(?![A-Za-zА-Яа-яЁё0-9])"
        ),
        "BaCl2",
    ),
    (
        re.compile(
            r"(?<![A-Za-zА-Яа-яЁё0-9])"
            r"(?:Mg\(NOz\)o|Mg\(NO3\)2|Mg\(NO3\)o)"
            r"(?![A-Za-zА-Яа-яЁё0-9])"
        ),
        "Mg(NO3)2",
    ),
    (
        re.compile(
            r"(?<![A-Za-zА-Яа-яЁё0-9])"
            r"(?:Ba\(NO[gд]\)o|Ba\(NO3\)2|Ba\(NOg\)o)"
            r"(?![A-Za-zА-Яа-яЁё0-9])"
        ),
        "Ba(NO3)2",
    ),
    (
        re.compile(r"(?<![A-Za-zА-Яа-яЁё0-9])Ca\(NO3\)z(?![A-Za-zА-Яа-яЁё0-9])"),
        "Ca(NO3)2",
    ),
    (
        re.compile(r"(?<![A-Za-zА-Яа-яЁё0-9])BaSO[,.]?l?(?![A-Za-zА-Яа-яЁё0-9])"),
        "BaSO4",
    ),
    (
        re.compile(r"(?<![A-Za-zА-Яа-яЁё0-9])SiO,(?![A-Za-zА-Яа-яЁё0-9])"),
        "SiO2",
    ),
    (
        re.compile(
            r"(?<![A-Za-zА-Яа-яЁё0-9])"
            r"(?:ЕеС1?3|ЕеС1з|FeClg)(?![A-Za-zА-Яа-яЁё0-9])"
        ),
        "FeCl3",
    ),
    (
        re.compile(r"(?<![A-Za-zА-Яа-яЁё0-9])AlCls(?![A-Za-zА-Яа-яЁё0-9])"),
        "AlCl3",
    ),
    (
        re.compile(r"(?<![A-Za-zА-Яа-яЁё0-9])Sid(?![A-Za-zА-Яа-яЁё0-9])"),
        "SiO2",
    ),
    (
        re.compile(r"(?<![A-Za-zА-Яа-яЁё0-9])CaSO,(?![A-Za-zА-Яа-яЁё0-9])"),
        "CaSO4",
    ),
    (
        re.compile(r"(?<![A-Za-zА-Яа-яЁё0-9])PbSO,(?![A-Za-zА-Яа-яЁё0-9])"),
        "PbSO4",
    ),
    (
        re.compile(r"(?<![A-Za-zА-Яа-яЁё0-9])AgsSO,(?![A-Za-zА-Яа-яЁё0-9])"),
        "Ag2SO4",
    ),
    (
        re.compile(r"(?<![A-Za-zА-Яа-яЁё0-9])(CaSQ)(,*)(?![A-Za-zА-Яа-яЁё0-9])"),
        r"CaSO4\2",
    ),
    (
        re.compile(r"(?<![A-Za-zА-Яа-яЁё0-9])Са\(СЮ\)[>2]?(?![A-Za-zА-Яа-яЁё0-9])"),
        "Ca(ClO)2",
    ),
    (
        re.compile(r"(?<![A-Za-zА-Яа-яЁё0-9])HgO9(?![A-Za-zА-Яа-яЁё0-9])"),
        "HgO",
    ),
    (
        re.compile(
            r"(?<![A-Za-zА-Яа-яЁё0-9])(?:AgoO|AgsO)(?![A-Za-zА-Яа-яЁё0-9])"
        ),
        "Ag2O",
    ),
    (
        re.compile(r"(?<![A-Za-zА-Яа-яЁё0-9])CloO(?![A-Za-zА-Яа-яЁё0-9])"),
        "Cl2O",
    ),
    (
        re.compile(r"(?<![A-Za-zА-Яа-яЁё0-9])BaCO3l\)?(?![A-Za-zА-Яа-яЁё0-9])"),
        "BaCO3",
    ),
    (
        re.compile(
            r"ZnCl2,?\s*\+\s*Het(?![A-Za-zА-Яа-яЁё0-9])"
        ),
        "ZnCl2 + H2↑",
    ),
    (
        re.compile(r"(?<![A-Za-zА-Яа-яЁё0-9])Het(?![A-Za-zА-Яа-яЁё0-9])"),
        "H2↑",
    ),
    (
        re.compile(
            r"(?<![A-Za-zА-Яа-яЁё0-9])(?:H[,.]SO[,.]4|H[,.]S0[,.]4)"
            r"(?![A-Za-zА-Яа-яЁё0-9])"
        ),
        "H2SO4",
    ),
]


def _formula_key(token: str) -> str:
    value = token.translate(CYRILLIC_TO_LATIN).upper()
    value = value.replace("»", "2").replace("›", "2").replace("«", "2")
    value = value.replace("$", "S")
    value = value.replace("0", "O")
    value = value.replace("з", "3").replace("З", "3")
    value = re.sub(r"[^A-Z0-9()]", "", value)
    return value


def _edit_distance(left: str, right: str) -> int:
    if left == right:
        return 0
    if len(left) < len(right):
        left, right = right, left
    previous = list(range(len(right) + 1))
    for i, left_char in enumerate(left, start=1):
        current = [i]
        for j, right_char in enumerate(right, start=1):
            insert = current[j - 1] + 1
            delete = previous[j] + 1
            replace = previous[j - 1] + (left_char != right_char)
            current.append(min(insert, delete, replace))
        previous = current
    return previous[-1]


ROMAN_NUMERALS = frozenset(
    {"I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X", "XI", "XII"}
)


def canonicalize_formula_token(token: str) -> str:
    """Return a canonical formula if *token* is a recognizable formula variant."""
    if not token or not LETTER_RE.search(token):
        return token
    if token in CANONICAL_FORMULAS:
        return token
    if re.search(r"[|\\/]", token):
        return token
    # Never rewrite ordinary Russian words.  A purely Cyrillic token without
    # digits/parentheses is prose unless it is a mixed-case chemical notation
    # with at least two uppercase letters (e.g. "СаО", "МаОН").  This keeps
    # pronouns ("Он", "Она", "Они", "По") and uppercase headings ("ВЫВОДЫ")
    # from becoming formulas through fuzzy matching.
    if not re.search(r"[A-Za-z]", token) and not re.search(r"[0-9()]", token):
        has_upper = re.search(r"[А-ЯЁ]", token) is not None
        has_lower = re.search(r"[а-яё]", token) is not None
        if not (has_upper and has_lower):
            return token
        if len(re.findall(r"[А-ЯЁ]", token)) < 2:
            return token
    # Roman numerals used for valences and table headers are not formulas.
    if token.upper() in ROMAN_NUMERALS:
        return token
    # Skip ordinary Russian words and long prose tokens.
    if re.search(r"[а-яё]{3,}", token):
        return token
    if len(token) > 18:
        return token
    match = re.match(r"^(\d*)(.+)$", token)
    if not match:
        return token
    coefficient, body = match.groups()
    if not re.search(r"[A-Za-zА-Яа-яЁё]", body):
        return token
    if body.count("(") != body.count(")") or body.count("[") != body.count("]"):
        return token
    # M(NO), m(H2SO4) etc. are quantities/variables wrapping a formula, not
    # formulas themselves; inner formulas are normalized by explicit rules.
    if re.match(r"^[A-Za-zА-Яа-яЁё]\(", body):
        return token
    # Formula-like body must contain a digit, parenthesis, or chemical-like
    # uppercase/punctuation pattern.  This avoids changing ordinary words.
    if not re.search(r"[0-9()]|^[A-ZА-ЯЁ][A-Za-zА-Яа-яЁё0-9()]*$", body):
        return token
    key = _formula_key(body)
    if not key:
        return token
    if key in CANONICAL_FORMULA_KEYS:
        return coefficient + CANONICAL_FORMULA_KEYS[key]
    if len(key) < 2:
        return token
    # Fuzzy matching is reserved for tokens that actually look like OCR-damaged
    # formulas (with digits or parentheses); pure letter words are too risky.
    if not re.search(r"[0-9()]", body):
        return token
    # Fuzzy match only when the key shares the first chemical symbol and is
    # close enough; short keys get a stricter threshold.
    max_distance = 2 if len(key) >= 5 else 1
    best: list[tuple[int, str]] = []
    for canonical_key, canonical in CANONICAL_FORMULA_KEYS.items():
        if canonical_key[0] != key[0]:
            continue
        # Avoid swapping distinct elements (e.g. ClO3 -> CrO3); OCR damage
        # usually preserves the leading element symbol.
        if len(key) >= 2 and canonical_key[:2] != key[:2]:
            continue
        distance = _edit_distance(key, canonical_key)
        if distance <= max_distance:
            best.append((distance, canonical))
    best.sort()
    if best and (len(best) == 1 or best[0][0] < best[1][0]):
        return coefficient + best[0][1]
    return token


def _split_token_affixes(token: str) -> tuple[str, str, str]:
    """Split punctuation around *token* without breaking bracket pairs."""
    match = re.match(
        r"^([(\[])(.*)([)\]])([.,;:!?»«\"'↑↓→]*)$", token
    )
    if match:
        prefix, core, close, suffix = match.groups()
        if (prefix, close) in {("(", ")"), ("[", "]")}:
            return prefix, core, close + suffix
    if re.search(r"[(\[]", token):
        # Do not strip a closing bracket that belongs to an inner formula.
        match = re.match(r"^(.*?)([.,;:!?»«\"'↑↓→]*)$", token)
    else:
        # Unmatched trailing brackets are OCR noise (e.g. "BaCO3l)").
        match = re.match(r"^(.*?)([.,;:!?»«\"'↑↓→)\]]*)$", token)
    if not match:
        return "", token, ""
    return "", match.group(1), match.group(2)


def canonicalize_formulas(text: str) -> str:
    """Fix known OCR formula errors and recognizable damaged formula tokens."""
    value = apply_prose_ocr_fixes(text)
    for pattern, replacement in FORMULA_TEXT_FIXES:
        value = pattern.sub(replacement, value)
    tokens = re.split(r"(\s+)", value)
    result = []
    for token in tokens:
        if not token or token.isspace():
            result.append(token)
            continue
        prefix, core, suffix = _split_token_affixes(token)
        if core:
            fixed = canonicalize_formula_token(core)
            token = prefix + fixed + suffix
        result.append(token)
    return "".join(result)


def normalize_yo(text: str) -> str:
    return text.replace("ё", "е").replace("Ё", "Е")


# Equations that Tesseract reliably drops from the scanned layout but that are
# visible on the page image.  Each rule is anchored by surrounding textbook
# text so it cannot inject content into unrelated pages.  Verified against the
# page image before being added; see docs/Локальный-RAG.md.
OCR_EQUATION_RECOVERY: list[tuple[re.Pattern[str], str]] = [
    (
        # Page 51: the centered equation is skipped by Tesseract, while the
        # preceding sentence ends with "фосфорного ангидрида РоОх:".
        re.compile(
            r"(фосфорного ангидрида\s+Р[оО][О0]?[хx]?:)"
            r"\s+(?=Число атомов кислорода)"
        ),
        r"\1 4P + 5O2 = 2P2O5. ",
    ),
    (
        # Page 73: the second and third equations on the hydrogen page are
        # missing or heavily damaged by Tesseract; both are verified on the
        # page image.  The hydrogen combustion equation is fixed separately.
        re.compile(
            r"(металлы\s+из\s+их\s+оксидов,\s+например:)\s+"
            r"(?=Применение\s+водорода\.)"
        ),
        r"\1 H2 + CuO = Cu + H2O. ",
    ),
]


def recover_ocr_equations(text: str) -> str:
    """Restore equations verified on the page image but missed by OCR."""
    for pattern, replacement in OCR_EQUATION_RECOVERY:
        text = pattern.sub(replacement, text)
    return text


def clean_ocr_text(raw: str) -> str:
    """Clean raw Tesseract page text while preserving paragraphs and formulas."""
    if not raw:
        return ""
    text = raw.replace("\r\n", "\n").replace("\r", "\n").replace("\f", "\n")
    text = re.sub(r"<[^>\n]{0,40}>", " ", text)
    text = text.replace("©", " ").replace("®", " ")
    # Tesseract sometimes reads the section sign as '$'.
    text = re.sub(r"(?m)^\s*\$\s*(?=\d)", "§ ", text)
    # Join line-break hyphenation of Russian words: "электронейтраль-\nными".
    text = re.sub(r"(?<=[А-Яа-яЁёA-Za-z])-\s*\n\s*(?=[а-яёa-z])", "", text)
    lines = []
    for line in text.split("\n"):
        line = re.sub(r"[ \t]+", " ", line).strip()
        if not line:
            lines.append("")
            continue
        letters = len(LETTER_RE.findall(line))
        if letters == 0 and not re.search(r"\d", line):
            continue
        if len(line) <= 3 and letters < 2 and not re.search(r"\d", line):
            continue
        # Drop obvious isolated OCR noise tokens, but keep short formulas.
        if len(line) == 1 and line not in "§":
            continue
        lines.append(line)

    paragraphs: list[str] = []
    buffer: list[str] = []
    for line in lines:
        if line:
            buffer.append(line)
        elif buffer:
            paragraphs.append(" ".join(buffer))
            buffer = []
    if buffer:
        paragraphs.append(" ".join(buffer))

    cleaned = []
    for paragraph in paragraphs:
        paragraph = re.sub(r"\s+", " ", paragraph).strip()
        if not paragraph:
            continue
        # Remove page-number-only paragraphs and residual page headers.
        if re.fullmatch(r"[-—–\s]*\d{1,3}[-—–\s]*", paragraph):
            continue
        paragraph = canonicalize_formulas(paragraph)
        cleaned.append(paragraph)
    return recover_ocr_equations("\n\n".join(cleaned))


@lru_cache(maxsize=1)
def _morph():
    if pymorphy3 is None:
        return None
    return pymorphy3.MorphAnalyzer()


@lru_cache(maxsize=50000)
def lemmatize_token(token: str) -> str:
    """Return a Russian normal form for *token*; Latin/formula tokens pass through."""
    if not token or not re.search(r"[а-яё]", token):
        return token
    if re.search(r"\d", token):
        return token
    morph = _morph()
    if morph is None:
        return token
    parsed = morph.parse(token)
    if not parsed:
        return token
    best_score = max(parse.score for parse in parsed)
    best_parses = [
        parse for parse in parsed if parse.score >= best_score - 1e-9
    ]
    # Morphological ambiguity with equal probabilities (e.g. "щелочи" also
    # parses as an imperative verb) should resolve to the nominal reading.
    chosen = next(
        (
            parse
            for parse in best_parses
            if parse.tag.POS in {"NOUN", "ADJF", "PRTF", "NUMR"}
        ),
        best_parses[0],
    )
    normal = chosen.normal_form
    return normal.replace("ё", "е")


def tokenize_ru(
    text: str,
    *,
    apply_formula_normalization: bool = True,
    lemmatize: bool = True,
    remove_stopwords: bool = True,
) -> list[str]:
    """Tokenize text for local BM25 with formula normalization and lemmatization."""
    value = canonicalize_formulas(text) if apply_formula_normalization else text
    value = normalize_yo(value).lower()
    tokens = []
    for token in TOKEN_RE.findall(value):
        if remove_stopwords and token in STOPWORDS:
            continue
        if lemmatize and re.search(r"[а-я]", token) and not re.search(r"\d", token):
            token = lemmatize_token(token)
        if remove_stopwords and token in STOPWORDS:
            continue
        if token:
            tokens.append(token)
    return tokens


def normalize_search_text(text: str) -> str:
    """Return lowercase, ё-normalized text with canonicalized formulas."""
    value = canonicalize_formulas(text)
    value = normalize_yo(value).lower()
    value = re.sub(r"\s+", " ", value).strip()
    return value


def normalize_term(text: str) -> str:
    """Normalize a short ontology/query term for matching."""
    value = normalize_yo(text).lower()
    value = re.sub(r"[^a-zа-я0-9#]+", " ", value)
    return " ".join(value.split())


def edit_distance(left: str, right: str) -> int:
    return _edit_distance(left, right)
