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
    }
)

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
        "CaCO3",
        "Na2CO3",
        "K2CO3",
        "NaCl",
        "KCl",
        "CaCl2",
        "MgCl2",
        "CuCl2",
        "ZnCl2",
        "FeCl2",
        "FeCl3",
        "AlCl3",
        "CuSO4",
        "FeSO4",
        "Fe2(SO4)3",
        "ZnSO4",
        "Na2SO4",
        "CaSO4",
        "NaNO3",
        "KNO3",
        "AgNO3",
        "Ca3(PO4)2",
        "P2O5",
        "P2O3",
        "SO2",
        "SO3",
        "CO2",
        "CO",
        "NO",
        "NO2",
        "N2O5",
        "CuO",
        "Cu2O",
        "FeO",
        "Fe2O3",
        "Fe3O4",
        "MgO",
        "CaO",
        "Al2O3",
        "ZnO",
        "K2O",
        "Na2O",
        "SiO2",
        "MnO2",
        "KMnO4",
        "KClO3",
        "O2",
        "H2",
        "N2",
        "Cl2",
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
        "NH3",
        "CH4",
        "C2H5OH",
        "CaO",
        "H2SO4",
        "NaHCO3",
        "Na2SiO3",
        "CaSiO3",
    }
)
CANONICAL_FORMULA_KEYS = {f.upper(): f for f in CANONICAL_FORMULAS}

# Targeted corrections for recurring OCR errors in the scanned textbook.
# These are deliberately explicit and reviewable; they only touch formula
# notation, not arbitrary prose.
FORMULA_TEXT_FIXES: list[tuple[re.Pattern[str], str]] = [
    # Equations / formulas with reliably observed OCR variants on key pages.
    (re.compile(r"2\s*H[,.]\s*0\s*=\s*O\.?T\s*\+\s*2\s*H[,.]\s*0"), "2H2O2 = O2↑ + 2H2O"),
    # Page 73: combustion of hydrogen; OCR reads H2 as H» and H2O as H,0.
    (
        re.compile(
            r"2\s*H[»›]\s*\+\s*O2\s*=\s*2\s*H[,.]?\s*[0О](?![A-Za-zА-Яа-яЁё0-9])"
        ),
        "2H2 + O2 = 2H2O",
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
    (re.compile(r"Н2\$|H2S(?![A-Za-z0-9])"), "H2S"),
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
    (re.compile(r"Н2О(?![A-Za-z0-9])"), "H2O"),
    (re.compile(r"Н2О2"), "H2O2"),
    (re.compile(r"СО2(?![A-Za-z0-9])"), "CO2"),
    (re.compile(r"СО(?![A-Za-z0-9])"), "CO"),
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


def canonicalize_formula_token(token: str) -> str:
    """Return a canonical formula if *token* is a recognizable formula variant."""
    if not token or not LETTER_RE.search(token):
        return token
    if token in CANONICAL_FORMULAS:
        return token
    # Never rewrite ordinary Russian words.  A purely Cyrillic token without
    # digits is a prose word unless it is a mixed-case formula such as "СаО".
    if re.fullmatch(r"[А-Яа-яЁё]+", token):
        if len(token) == 1 or token.islower():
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
    # Formula-like body must contain a digit, parenthesis, or chemical-like
    # uppercase/punctuation pattern.  This avoids changing ordinary words.
    if not re.search(r"[0-9()]|^[A-ZА-ЯЁ][A-Za-zА-Яа-яЁё0-9()]*$", body):
        return token
    key = _formula_key(body)
    if not key:
        return token
    if key in CANONICAL_FORMULA_KEYS:
        return coefficient + CANONICAL_FORMULA_KEYS[key]
    # Fuzzy match only when the key shares the first chemical symbol and is
    # close enough; short keys get a stricter threshold.
    max_distance = 2 if len(key) >= 5 else 1
    best: list[tuple[int, str]] = []
    for canonical_key, canonical in CANONICAL_FORMULA_KEYS.items():
        if canonical_key[0] != key[0]:
            continue
        distance = _edit_distance(key, canonical_key)
        if distance <= max_distance:
            best.append((distance, canonical))
    best.sort()
    if best and (len(best) == 1 or best[0][0] < best[1][0]):
        return coefficient + best[0][1]
    return token


def canonicalize_formulas(text: str) -> str:
    """Fix known OCR formula errors and recognizable damaged formula tokens."""
    value = text
    for pattern, replacement in FORMULA_TEXT_FIXES:
        value = pattern.sub(replacement, value)
    tokens = re.split(r"(\s+)", value)
    result = []
    for token in tokens:
        if not token or token.isspace():
            result.append(token)
            continue
        match = re.match(r"^([(\[]?)(.*?)([.,;:!?»«\"')\]↑↓→]*)$", token)
        if not match:
            result.append(token)
            continue
        prefix, core, suffix = match.groups()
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
