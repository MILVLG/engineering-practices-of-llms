"""Deterministic verifier for all 24 func_name rules in allenai/RLVR-IFeval."""

import json
import os
import re
from pathlib import Path
from typing import Any, Dict, Optional

import nltk
from nltk.tabdata import PunktDecoder
from nltk.tokenize.punkt import PunktParameters, PunktSentenceTokenizer

_PUNKT_TOKENIZER = None


def _find_nltk_root() -> Optional[Path]:
    candidates = [
        os.environ.get("NLTK_DATA"),
        "/work/cache/nltk-data",
        "/work/eval/nltk",
        "/work/ep3-shared/cache/nltk-data",
        "/data/admin1/ep3/cache/nltk-data",
        "/workspace/ep3-shared/cache/nltk-data",
        "/data/ep3-shared/cache/nltk-data",
    ]
    for c in candidates:
        if c and (Path(c) / "tokenizers/punkt_tab/english").is_dir():
            return Path(c)
    return None


def _get_sentence_tokenizer() -> PunktSentenceTokenizer:
    global _PUNKT_TOKENIZER
    if _PUNKT_TOKENIZER is not None:
        return _PUNKT_TOKENIZER
    nltk_root = _find_nltk_root()
    if nltk_root is not None:
        english_dir = nltk_root / "tokenizers/punkt_tab/english"
        decoder = PunktDecoder()
        params = PunktParameters()
        for name, field, decode in (
            ("collocations.tab", "collocations", decoder.tab2tups),
            ("sent_starters.txt", "sent_starters", decoder.txt2set),
            ("abbrev_types.txt", "abbrev_types", decoder.txt2set),
            ("ortho_context.tab", "ortho_context", decoder.tab2intdict),
        ):
            with (english_dir / name).open(encoding="utf-8") as source:
                setattr(params, field, decode(source))
        _PUNKT_TOKENIZER = PunktSentenceTokenizer(params)
    else:
        _PUNKT_TOKENIZER = nltk.data.load("tokenizers/punkt/english.pickle")
    return _PUNKT_TOKENIZER


def _count_sentences(text: str) -> int:
    text = text.strip()
    if not text:
        return 0
    return len(_get_sentence_tokenizer().tokenize(text))


def _count_words(text: str) -> int:
    return len(re.findall(r"\w+", text))


def _check_quantifier(actual: int, target: int, quantifier: Optional[str]) -> bool:
    q = (quantifier or "").strip().lower()
    if q in ("at least", "at_least", ">="):
        return actual >= target
    if q in ("at most", "at_most", "<=", "less than"):
        return actual <= target
    if q in ("around", "approximately", "about"):
        tol = max(1, int(round(target * 0.1)))
        return abs(actual - target) <= tol
    return actual == target


def _verify_keywords(text: str, kw: Dict[str, Any]) -> bool:
    keywords = kw.get("keyword_list") or []
    lower = text.lower()
    return all(re.search(re.escape(str(w).lower()), lower) is not None for w in keywords)


def _verify_keyword_frequency(text: str, kw: Dict[str, Any]) -> bool:
    word = str(kw.get("word") or "").strip()
    n = int(kw.get("N") or 0)
    if not word:
        return False
    matches = re.findall(r"\b" + re.escape(word) + r"\b", text, flags=re.IGNORECASE)
    if not matches:
        matches = re.findall(re.escape(word), text, flags=re.IGNORECASE)
    return len(matches) == n


def _validate_forbidden_words(text: str, kw: Dict[str, Any]) -> bool:
    words = kw.get("forbidden_words") or []
    for w in words:
        if re.search(r"\b" + re.escape(str(w)) + r"\b", text, flags=re.IGNORECASE):
            return False
    return True


def _verify_letter_frequency(text: str, kw: Dict[str, Any]) -> bool:
    letter = str(kw.get("letter") or "").lower()
    n = int(kw.get("N") or 0)
    if not letter:
        return False
    return text.lower().count(letter) == n


def _validate_lowercase(text: str, kw: Dict[str, Any]) -> bool:
    return bool(text.strip()) and text == text.lower()


def _validate_uppercase(text: str, kw: Dict[str, Any]) -> bool:
    return bool(text.strip()) and text == text.upper()


def _validate_frequency_capital_words(text: str, kw: Dict[str, Any]) -> bool:
    words = re.findall(r"\b[A-Za-z]+\b", text)
    cap_count = sum(1 for w in words if w.isupper() and len(w) >= 1)
    return _check_quantifier(cap_count, int(kw.get("N") or 0), kw.get("quantifier"))


def _validate_word_constraint(text: str, kw: Dict[str, Any]) -> bool:
    return _check_quantifier(_count_words(text), int(kw.get("N") or 0), kw.get("quantifier"))


def _verify_sentence_constraint(text: str, kw: Dict[str, Any]) -> bool:
    return _check_quantifier(_count_sentences(text), int(kw.get("N") or 0), kw.get("quantifier"))


def _verify_paragraph_count(text: str, kw: Dict[str, Any]) -> bool:
    n = int(kw.get("N") or 0)
    paragraphs = re.split(r"\s?\*\s?\*\s?\*\s?", text)
    valid = [p for p in paragraphs if p.strip()]
    if len(valid) != n:
        return False
    if len(paragraphs) != n:
        if paragraphs and not paragraphs[0].strip() and not paragraphs[-1].strip():
            return False
    return True


def _validate_paragraphs(text: str, kw: Dict[str, Any]) -> bool:
    n = int(kw.get("N") or 0)
    idx = int(kw.get("i") or 1)
    first_word = str(kw.get("first_word") or "").strip().lower()
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text.strip()) if p.strip()]
    if len(paragraphs) != n or idx < 1 or idx > len(paragraphs):
        return False
    target_para = paragraphs[idx - 1]
    tokens = re.findall(r"\w+", target_para)
    if not tokens:
        return False
    return tokens[0].lower() == first_word


def _verify_bullet_points(text: str, kw: Dict[str, Any]) -> bool:
    n = int(kw.get("N") or 0)
    bullets_star = re.findall(r"^\s*\*[^\*].*$", text, flags=re.MULTILINE)
    bullets_dash = re.findall(r"^\s*-\s+.*$", text, flags=re.MULTILINE)
    return (len(bullets_star) + len(bullets_dash)) == n


def _validate_highlighted_sections(text: str, kw: Dict[str, Any]) -> bool:
    n = int(kw.get("N") or 0)
    highlights = re.findall(r"\*[^\n\*]+\*", text)
    double_highlights = re.findall(r"\*\*[^\n\*]+\*\*", text)
    count = 0
    for h in highlights:
        if h.strip("*").strip():
            count += 1
    for h in double_highlights:
        if h.strip("*").strip():
            count += 1
    return count >= n


def _validate_sections(text: str, kw: Dict[str, Any]) -> bool:
    n = int(kw.get("N") or 0)
    splitter = str(kw.get("section_splitter") or "Section").strip()
    pattern = r"\s?" + re.escape(splitter) + r"\s?\d+\s?"
    sections = re.split(pattern, text)
    num_sections = len(sections) - 1
    return num_sections >= n


def _validate_placeholders(text: str, kw: Dict[str, Any]) -> bool:
    n = int(kw.get("N") or 0)
    placeholders = re.findall(r"\[.*?\]", text)
    return len(placeholders) >= n


def _verify_postscript(text: str, kw: Dict[str, Any]) -> bool:
    marker = str(kw.get("postscript_marker") or "P.S.").strip()
    if marker == "P.P.S":
        pat = r"\s*p\.\s?p\.\s?s.*$"
    elif marker == "P.S.":
        pat = r"\s*p\.\s?s\..*$"
    else:
        pat = r"\s*" + re.escape(marker.lower()) + r".*$"
    return re.search(pat, text.lower(), flags=re.MULTILINE) is not None


def _validate_end(text: str, kw: Dict[str, Any]) -> bool:
    end_phrase = str(kw.get("end_phrase") or "").strip().strip('"').lower()
    if not end_phrase:
        return False
    cleaned = text.strip().strip('"').lower()
    return cleaned.endswith(end_phrase)


def _validate_no_commas(text: str, kw: Dict[str, Any]) -> bool:
    return bool(text.strip()) and ("," not in text)


def _validate_quotation(text: str, kw: Dict[str, Any]) -> bool:
    s = text.strip()
    return len(s) > 2 and s[0] == '"' and s[-1] == '"'


def _validate_title(text: str, kw: Dict[str, Any]) -> bool:
    matches = re.findall(r"<<[^\n]+>>", text)
    return any(m.lstrip("<").rstrip(">").strip() for m in matches)


def _validate_two_responses(text: str, kw: Dict[str, Any]) -> bool:
    parts = text.split("******")
    valid = [p.strip() for p in parts if p.strip()]
    return len(valid) == 2 and valid[0] != valid[1]


def _validate_json_format(text: str, kw: Dict[str, Any]) -> bool:
    s = text.strip()
    s = re.sub(r"^```(?:json|JSON)?\s*", "", s)
    s = re.sub(r"\s*```$", "", s).strip()
    if not s:
        return False
    try:
        json.loads(s)
        return True
    except Exception:
        return False


def _validate_repeat_prompt(text: str, kw: Dict[str, Any]) -> bool:
    orig = str(kw.get("original_prompt") or "").strip()
    if not orig:
        return False
    return text.strip().lower().startswith(orig.lower())


def _validate_choice(text: str, kw: Dict[str, Any]) -> bool:
    options_raw = kw.get("options")
    s = text.strip()
    if not s:
        return False
    if isinstance(options_raw, list):
        opts = [str(o).strip() for o in options_raw if str(o).strip()]
    else:
        raw = str(options_raw or "")
        if "/" in raw:
            opts = [o.strip() for o in raw.split("/") if o.strip()]
        else:
            opts = [o.strip() for o in raw.split(",") if o.strip()]
    if not opts:
        return False
    return any(o in s for o in opts)


VERIFIERS = {
    "verify_keywords": _verify_keywords,
    "verify_keyword_frequency": _verify_keyword_frequency,
    "validate_forbidden_words": _validate_forbidden_words,
    "verify_letter_frequency": _verify_letter_frequency,
    "validate_lowercase": _validate_lowercase,
    "validate_uppercase": _validate_uppercase,
    "validate_frequency_capital_words": _validate_frequency_capital_words,
    "validate_word_constraint": _validate_word_constraint,
    "verify_sentence_constraint": _verify_sentence_constraint,
    "verify_paragraph_count": _verify_paragraph_count,
    "validate_paragraphs": _validate_paragraphs,
    "verify_bullet_points": _verify_bullet_points,
    "validate_highlighted_sections": _validate_highlighted_sections,
    "validate_sections": _validate_sections,
    "validate_placeholders": _validate_placeholders,
    "verify_postscript": _verify_postscript,
    "validate_end": _validate_end,
    "validate_no_commas": _validate_no_commas,
    "validate_quotation": _validate_quotation,
    "validate_title": _validate_title,
    "validate_two_responses": _validate_two_responses,
    "validate_json_format": _validate_json_format,
    "validate_repeat_prompt": _validate_repeat_prompt,
    "validate_choice": _validate_choice,
}


def verify_ifeval(completion: str, ground_truth: str) -> float:
    """Return 1.0 if completion satisfies the RLVR-IFeval constraint JSON, else 0.0."""
    if not completion or not ground_truth:
        return 0.0
    try:
        spec = json.loads(ground_truth) if isinstance(ground_truth, str) else ground_truth
    except Exception:
        return 0.0
    if not isinstance(spec, dict):
        return 0.0
    func_name = spec.get("func_name")
    fn = VERIFIERS.get(func_name)
    if fn is None:
        return 0.0
    try:
        return 1.0 if fn(completion, spec) else 0.0
    except Exception:
        return 0.0


def self_test():
    cases = [
        ("verify_keywords", {"keyword_list": ["alpha", "beta"]}, "Alpha and beta here.", "Only alpha."),
        ("verify_keyword_frequency", {"word": "cat", "N": 2}, "A cat saw another cat.", "One cat."),
        ("validate_forbidden_words", {"forbidden_words": ["bad", "evil"]}, "Good text only.", "This is bad."),
        ("verify_letter_frequency", {"letter": "z", "N": 3}, "zzz ok", "zz ok"),
        ("validate_lowercase", {}, "all lowercase text", "Has Upper"),
        ("validate_uppercase", {}, "ALL UPPERCASE TEXT", "has lower"),
        ("validate_frequency_capital_words", {"N": 2, "quantifier": "at least"}, "HELLO WORLD ok", "HELLO ok"),
        ("validate_word_constraint", {"N": 5, "quantifier": "at least"}, "one two three four five", "one two"),
        ("verify_sentence_constraint", {"N": 2, "quantifier": "around"}, "Hello there. Goodbye now.", "One. Two. Three. Four. Five."),
        ("verify_paragraph_count", {"N": 2}, "Para one * * * Para two", "Just one para"),
        ("validate_paragraphs", {"N": 2, "i": 2, "first_word": "second"}, "First para.\n\nSecond para here.", "First para.\n\nWrong word."),
        ("verify_bullet_points", {"N": 2}, "* one\n* two", "* one"),
        ("validate_highlighted_sections", {"N": 2}, "*a* and *b*", "*only one*"),
        ("validate_sections", {"N": 2, "section_splitter": "Section"}, "Intro Section 1 body Section 2 body", "Section 1 only"),
        ("validate_placeholders", {"N": 2}, "Hello [name] from [city].", "No bracket"),
        ("verify_postscript", {"postscript_marker": "P.S."}, "Body\nP.S. Note", "Body only"),
        ("validate_end", {"end_phrase": "Oh no."}, "Something happened. Oh no.", "Something else."),
        ("validate_no_commas", {}, "No punctuation issue here.", "Has, comma."),
        ("validate_quotation", {}, '"Quoted response."', "Not quoted."),
        ("validate_title", {}, "<<My Title>>\nBody", "No title"),
        ("validate_two_responses", {}, "First answer.\n******\nSecond answer.", "Single answer."),
        ("validate_json_format", {}, '```json\n{"a": 1}\n```', "not json"),
        ("validate_repeat_prompt", {"original_prompt": "Ask me"}, "Ask me\nHere is answer.", "Here is answer."),
        ("validate_choice", {"options": "a), b), c)"}, "My choice is b)", "None"),
    ]
    assert len(cases) == len(VERIFIERS) == 24
    for fn_name, extra, pos, neg in cases:
        spec = json.dumps({"func_name": fn_name, **extra})
        assert verify_ifeval(pos, spec) == 1.0, f"Positive failed for {fn_name}"
        assert verify_ifeval(neg, spec) == 0.0, f"Negative failed for {fn_name}"
    print("ifeval_verifier self-test passed (24/24 rules verified)", flush=True)


if __name__ == "__main__":
    self_test()
