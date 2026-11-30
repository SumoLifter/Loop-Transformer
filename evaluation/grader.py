"""Answer extraction and typed math verification for the Loop SFT/GRPO stage."""

from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
import json
import re
import unicodedata

from .rational import exact_rational
from .symbolic import parse_answer, parse_exact


FINAL = re.compile(r"^(?:the\s+)?(?:final\s+answer|answer|最终答案|答案|####)\s*(?:is\b|为|是)?\s*[:：]?\s*(.*)$", re.I)
BOX = re.compile(r"\\(?:boxed|fbox)\s*\{")
TAG = re.compile(r"<answer>\s*([^<>]+?)\s*</answer>\s*$", re.I | re.S)
TENTATIVE = re.compile(r"\b(?:try|tried|assume|guess that|incorrect|wrong|however|might be|not (?:the|a) (?:answer|solution|result)|instead)\b|假设|试算|猜测|错误", re.I)
CONCLUSION = re.compile(r"\b(?:therefore|thus|hence|so|finally|conclusion|(?:the )?(?:correct|final) answer|in total)\b|所以|因此|故|最终|答案", re.I)
NUMERAL = re.compile(r"(?<![\w.])(?:[+-]?\\?\$\s*)?[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?:\s*/\s*\d+)?(?:\\?%)?(?![\w.])")
PREFIX = "MOPD_TYPED_V1:"


def strip_surface(text):
    text = unicodedata.normalize("NFC", str(text)).strip().strip("*").strip().rstrip("。；;")
    if text.endswith(".") and not text.endswith("..."):
        text = text[:-1].rstrip()
    for left, right in (("$$", "$$"), ("$", "$"), (r"\(", r"\)"), (r"\[", r"\]")):
        if text.startswith(left) and text.endswith(right) and len(text) > len(left) + len(right):
            text = text[len(left):-len(right)].strip()
            break
    return text.replace("−", "-").replace("％", "%")


def box_at(line, match):
    depth = 1
    for index in range(match.end(), len(line)):
        depth += (line[index] == "{") - (line[index] == "}")
        if depth == 0:
            return line[match.end():index].strip(), index + 1
    return None


def box_value(line, *, prose=False):
    matches = list(BOX.finditer(line))
    if not matches:
        return None
    match = matches[-1]
    if TENTATIVE.search(line[:match.start()]) or not (box := box_at(line, match)):
        return None
    body, stop = box
    tail = re.sub(r"^(?:\s|\$|\\\]|\\\)|\.)+", "", line[stop:]).strip()
    tail = re.sub(r"\\end\{(?:align|aligned|equation|gather)\*?\}\s*$", "", tail).strip(" .")
    if not tail:
        return body
    if unit_value(f"{body} {tail}") is not None:
        return f"{body} {tail}"
    if not prose or TENTATIVE.search(tail) or re.search(r"[=+]|\b(?:but|instead)\b", tail, re.I):
        return None
    if len(tail) > 140 or re.search(r"\\(?:frac|sqrt|times|cdot)", tail):
        return None
    if NUMERAL.search(tail) and not CONCLUSION.search(line[:match.start()]):
        return None
    for end in range(min(4, len(tail.split())), 0, -1):
        candidate = f"{body} {' '.join(tail.split()[:end])}"
        if unit_value(candidate) is not None:
            return candidate
    return body


def terminal_text(text):
    text = text.strip().rstrip("。.")
    text = re.sub(r"\\end\{(?:align|aligned|equation|gather)\*?\}\s*$", "", text).rstrip()
    while text.endswith((r"\]", r"\)")):
        text = text[:-2].rstrip()
    return text


@dataclass(frozen=True)
class Surface:
    text: str
    method: str


def extract(response, *, capped=False):
    if "</think>" in response:
        response = response.rsplit("</think>", 1)[-1]
    if "<think>" in response:
        return None
    text = terminal_text(response)
    if not text:
        return None
    if tag := TAG.search(text):
        return Surface(strip_surface(tag[1]), "answer_tag")
    last = strip_surface(text.rsplit("\n", 1)[-1].replace("**", ""))
    marked = FINAL.fullmatch(last)
    if marked and marked[1].strip():
        answer = strip_surface(marked[1])
        boxed = box_value(answer, prose=not capped)
        if capped and not boxed:
            return None
        return Surface(boxed or answer, "final_marker")
    if boxed := box_value(last, prose=not capped):
        return Surface(boxed, "box")
    if capped or BOX.search(last) or TENTATIVE.search(last):
        return None
    if CONCLUSION.search(last) or ('\n' not in text and re.search(r"\b(?:is|are|has|costs?|equals?)\b", last, re.I)):
        if plain := conclusion_value(last):
            return Surface(plain, "terminal_prose")
    if len(last) <= 160 and ("\n" not in text or value(last) is not None):
        return Surface(last, "bare")
    return None


def conclusion_value(line):
    """Recognize a single number in a conclusive sentence, never a last-number search."""
    numbers = list(NUMERAL.finditer(line))
    if len(numbers) != 1 or TENTATIVE.search(line):
        return None
    match = numbers[0]
    suffix = strip_surface(line[match.end():]).strip("$ ")
    if re.search(r"[=+<>]|\b(?:but|or|if|unless|because)\b", suffix, re.I):
        return None
    number = match[0]
    for end in range(min(4, len(suffix.split())), 0, -1):
        candidate = f"{number} {' '.join(suffix.split()[:end])}"
        if unit_value(candidate) is not None:
            return candidate
    return number


UNIT_GROUPS = {
    "length": {"mm": 1, "cm": 10, "m": 1000, "km": 1_000_000,
               "in": Fraction(127, 5), "ft": Fraction(1524, 5),
               "yd": Fraction(4572, 5), "mi": Fraction(1609344)},
    "mass": {"mg": 1, "g": 1000, "kg": 1_000_000},
    "volume": {"ml": 1, "l": 1000},
    "time": {"s": 1, "min": 60, "h": 3600, "day": 86400, "week": 604800},
    "currency_usd": {"usd": 100, "cent": 1},
}
UNIT_ALIASES = {
    "millimeter": "mm", "centimeter": "cm", "meter": "m", "kilometer": "km",
    "millimetre": "mm", "centimetre": "cm", "metre": "m", "kilometre": "km",
    "inch": "in", "foot": "ft", "feet": "ft", "yard": "yd", "mile": "mi",
    "milligram": "mg", "gram": "g", "kilogram": "kg", "milliliter": "ml", "liter": "l",
    "millilitre": "ml", "litre": "l", "second": "s", "minute": "min", "hour": "h",
    "hr": "h", "dollar": "usd", "公里": "km", "千米": "km", "厘米": "cm", "米": "m",
    "毫米": "mm", "秒": "s", "分钟": "min", "小时": "h", "千克": "kg", "公斤": "kg",
    "克": "g", "美元": "usd", "毫升": "ml", "升": "l", "个": "count",
}
UNIT_WORDS = set(UNIT_ALIASES) | {key for group in UNIT_GROUPS.values() for key in group}
UNIT_SUFFIX = re.compile(r"^(.+?)\s*(?:\\(?:text|mathrm)\s*\{([^{}]+)\}|([a-zA-Z一-鿿]+))\s*(?:\^?\{?([23²³])\}?)?$")


def unit_descriptor(label, exponent=None):
    label = label.lower().strip()
    if label.startswith(("square ", "cubic ")):
        mode, label = label.split(maxsplit=1)
        exponent = {"square": "2", "cubic": "3"}[mode]
    unit = UNIT_ALIASES.get(label, label)
    if label not in UNIT_WORDS and label.endswith("s"):
        unit = UNIT_ALIASES.get(label[:-1], label[:-1])
    exponent = int((exponent or "1").translate(str.maketrans("²³", "23")))
    for dimension, units in UNIT_GROUPS.items():
        if unit in units and (exponent == 1 or dimension == "length"):
            return (dimension, exponent, unit, units[unit] ** exponent)
    return None


def unit_value(text):
    text = text.replace(r"\,", " ").strip()
    if currency := re.fullmatch(r"([+-]?)\\?\$\s*(.+)", text):
        number = exact_rational(currency[1] + currency[2])
        if number is not None:
            return ("quantity", "currency_usd", 1, "usd", number)
    if match := UNIT_SUFFIX.fullmatch(text):
        number = exact_rational(strip_surface(match[1]))
        if number is not None and (unit := unit_descriptor(match[2] or match[3], match[4])):
            return ("quantity", *unit[:3], number)
    return None


def asked_unit(prompt):
    words = "|".join(sorted(map(re.escape, UNIT_WORDS), key=len, reverse=True))
    pattern = rf"(?i)\b(?:how many|in)\s+((?:square |cubic )?(?:{words})s?)\b|(?:以|单位[为是])({words})"
    matches = list(re.finditer(pattern, prompt or ""))
    if not matches:
        return None
    match = matches[-1]
    return unit_descriptor(match[1] or match[2])


@lru_cache(maxsize=32768)
def context_unit(prompt, dimension):
    asked = asked_unit(prompt)
    if asked:
        return asked
    if dimension == "currency_usd" and re.search(r"\$\s*\d|\b(?:dollars?|USD)\b|美元", prompt, re.I):
        return unit_descriptor("usd")
    # When the wording supplies one unit for every measured quantity, a
    # reference with no unit may be shorthand for the same unit.
    found = set()
    for match in re.finditer(r"(?i)\d[\s-]*(?:\\(?:text|mathrm)\{)?([a-z]{1,15})\b", prompt):
        unit = unit_descriptor(match[1])
        if unit and unit[0] == dimension:
            found.add(unit)
    return next(iter(found)) if len(found) == 1 else None


@lru_cache(maxsize=32768)
def value(text):
    raw = strip_surface(text)
    if not raw or len(raw) > 160:
        return None
    if quantity := unit_value(raw):
        return quantity
    number = exact_rational(raw)
    if number is not None:
        return ("scalar", number)
    if choice := re.fullmatch(r"\\(?:text|mathrm)\s*\{\s*\(?([A-E])\)?\s*\}", raw):
        return ("choice", choice[1])
    if re.fullmatch(r"\(?[A-E]\)?", raw):
        return ("choice", raw.strip("()"))
    if counted := re.fullmatch(r"(.+?)\s*\\(?:text|mathrm)\s*\{\s*([A-Za-z][A-Za-z &/-]{0,56})\s*\}", raw):
        number = exact_rational(counted[1].strip().removesuffix(r"\,"))
        if number is not None:
            return ("counted", counted[2].strip(), number)
    raw = raw.replace("，", ",").replace("∪", r"\cup").replace("∞", r"\infty")
    raw = raw.replace("±", r"\pm ").replace("°", r"^\circ")
    if raw.startswith("{") and raw.endswith("}") and "," in raw:
        raw = r"\{" + raw[1:-1] + r"\}"
    # The existing bounded parser is used for closed-form numbers and typed
    # containers. Keep nested/repeated exponent towers out of its grammar.
    if raw.count("^") > 6 or re.search(r"\^.{0,16}\^", raw) and re.search(r"\^\s*[({]", raw):
        return None
    try:
        parsed = parse_answer(raw)
        if parsed is None and re.search(r"[a-z]", raw) and re.fullmatch(r"[a-zA-Z0-9\s()+*^-]+", raw):
            expr = parse_exact(raw)
            if expr is not None and expr.free_symbols:
                import sympy
                parsed = ("polynomial", sympy.Poly(expr, *sorted(expr.free_symbols, key=str)).as_expr())
        if parsed is not None and parsed[0] == "quantity" and len(parsed) == 3:
            return ("counted", parsed[1], parsed[2])
        return parsed
    except (ArithmeticError, ValueError, TypeError, RecursionError):
        return None


def same_value(expected, predicted, prompt=""):
    if expected == predicted:
        return True
    kinds = expected[0], predicted[0]
    if kinds == ("quantity", "quantity") and expected[1:3] == predicted[1:3]:
        units = UNIT_GROUPS[expected[1]]
        return expected[4] * units[expected[3]] ** expected[2] == predicted[4] * units[predicted[3]] ** predicted[2]
    if set(kinds) == {"quantity", "scalar"}:
        quantity, scalar = (expected, predicted) if kinds[0] == "quantity" else (predicted, expected)
        asked = context_unit(prompt, quantity[1])
        return bool(asked and asked[:3] == quantity[1:4] and quantity[4] == scalar[1])
    if set(kinds) == {"degrees", "scalar"}:
        return bool(re.search(r"\b(?:in|how many|number of) degrees\b|度数|以度", prompt, re.I) and expected[1] == predicted[1])
    if kinds == ("interval", "interval"):
        return frozenset(expected[1]) == frozenset(predicted[1])
    if kinds == ("scalar", "scalar"):
        return expected[1] == predicted[1]
    if set(kinds) == {"counted", "scalar"}:
        counted, scalar = (expected, predicted) if kinds[0] == "counted" else (predicted, expected)
        return counted[2] == scalar[1] and count_context(prompt, counted[1])
    if kinds == ("counted", "counted"):
        return counted_words(expected[1]) == counted_words(predicted[1]) and expected[2] == predicted[2]
    if set(kinds) <= {"polynomial", "symbolic"}:
        import sympy
        a, b = expected[1], predicted[1]
        generators = sorted(a.free_symbols | b.free_symbols, key=str)
        if generators and a.is_polynomial(*generators) and b.is_polynomial(*generators):
            return sympy.Poly(a, *generators) == sympy.Poly(b, *generators)
    if expected[0] == "assignment" and predicted[0] == "scalar":
        return bool(re.search(rf"(?i)\b(?:(?:find|solve for|value of)\s+\$?{re.escape(expected[1])}\b|solve the equation|valid solution|find (?:the )?(?:positive |negative |real )?solution)", prompt)
                    and expected[2] == predicted[1])
    return False


def counted_words(label):
    return re.findall(r"[a-z]+", label.lower())


def count_context(prompt, label):
    pattern = r"(?i)(?:how many|(?:total )?number of)\s+([^?!\n]{2,90})"
    request = list(re.finditer(pattern, prompt))
    if not request:
        return False
    question = re.split(r"\b(?:did|does|do|will|would|can|could|were|are|is|was|has|have)\b", request[-1][1], maxsplit=1, flags=re.I)[0]
    words = {w.rstrip("s") for w in counted_words(question)}
    label_words = {w.rstrip("s") for w in counted_words(label) if w not in {"the", "of", "or", "and", "with"}}
    return bool(label_words and label_words & words)


@dataclass(frozen=True)
class Grade:
    correct: bool
    method: str
    answer_type: str
    extracted: str | None


def reference_surface(reference):
    text = str(reference).strip()
    if text.startswith(PREFIX):
        return strip_surface(json.loads(text[len(PREFIX):])["answer"])
    return strip_surface(box_value(strip_surface(text), prose=True) or text)


def grade(reference, response, prompt="", *, capped=False):
    gold = reference_surface(reference)
    expected = value(gold)
    kind = expected[0] if expected is not None else "text_or_unsupported"
    candidate = extract(response, capped=capped)
    if candidate is None:
        return Grade(False, "no_complete_final", kind, None)
    if gold and gold.casefold() == candidate.text.casefold() and (expected is None or gold == candidate.text):
        return Grade(True, "exact", kind, candidate.text)
    actual = value(candidate.text)
    if expected is not None and actual is not None and same_value(expected, actual, prompt):
        return Grade(True, "typed_equivalence", kind, candidate.text)
    if kind == "scalar" and actual and actual[0] == "scalar" and candidate.text.endswith("%") and "%" not in gold:
        if (re.search(r"\b(?:what|which|as a|as an|as|in)\s+(?:whole\s+)?percent(?:age)?\b|百分之几|百分比", prompt, re.I)
                and expected[1] == actual[1] * 100):
            return Grade(True, "explicit_percent_unit", kind, candidate.text)
    if expected is not None and expected[0] == "choice" and actual is not None and actual[0] != "choice":
        items = list(re.finditer(r"\(([A-E])\)\s*", prompt))
        for i, item in enumerate(items):
            if item[1] == expected[1]:
                option = value(prompt[item.end():items[i + 1].start() if i + 1 < len(items) else len(prompt)])
                if option and same_value(option, actual, prompt):
                    return Grade(True, "choice_value", kind, candidate.text)
    return Grade(False, "different" if expected is not None and actual is not None else "unverified_form",
                 kind, candidate.text)


def compute_score(data_source, solution_str, ground_truth, extra_info=None, **kwargs):
    """MOPD/verl reward adapter. The same typed comparison runs in offline evaluation."""
    if data_source.rsplit("/", 1)[-1] != "math":
        raise ValueError(f"Expected math reward data, found {data_source!r}")
    info = extra_info or {}
    result = grade(ground_truth, solution_str, info.get("prompt") or "",
                   capped=info.get("finish_reason") == "length")
    return {"score": float(result.correct), "correct": float(result.correct),
            "answer_extracted": float(result.extracted is not None),
            "verified_form": float(result.method not in {"unverified_form", "no_complete_final"}),
            "answer_type": result.answer_type, "method": result.method}
