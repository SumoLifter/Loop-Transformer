"""Opt-in math GRPO reward for exact, unit-free rational answers."""

from __future__ import annotations

from fractions import Fraction
import re


_DECIMAL = re.compile(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE]([+-]?[0-9]{1,3}))?")
_GROUPED = re.compile(r"[+-]?[0-9]{1,3}(?:,[0-9]{3})+(?:\.[0-9]+)?")
_SLASH = re.compile(r"([+-]?[0-9]+)\s*/\s*([+-]?[0-9]+)")
_LATEX = re.compile(r"([+-]?)\s*\\[dt]?frac\s*\{\s*([+-]?[0-9]+)\s*\}\s*\{\s*([+-]?[0-9]+)\s*\}")
_LATEX_SHORT = re.compile(r"([+-]?)\s*\\[dt]?frac\s*([0-9])\s*([0-9])")
_MARKER = re.compile(r"(?:final answer|answer|最终答案|答案)\s*[:：]\s*(.+)", re.IGNORECASE)
_TAG = re.compile(r"<answer>\s*([^<>]*?)\s*</answer>\s*$", re.IGNORECASE)
_BOX = re.compile(r"\\boxed\s*\{")


def _unbox(text: str, start: int) -> str | None:
    depth = 1
    for pos in range(start, len(text)):
        if text[pos] == "{":
            depth += 1
        elif text[pos] == "}":
            depth -= 1
            if depth == 0:
                return text[start:pos] if not text[pos + 1:].strip() else None
    return None


def exact_rational(text: str | None) -> Fraction | None:
    """Parse a bounded literal with exact arithmetic and no unit coercion."""
    if not isinstance(text, str):
        return None
    text = text.strip().replace("−", "-")
    if len(text) > 160:
        return None
    for _ in range(3):
        for left, right in (("$$", "$$"), ("$", "$"), (r"\(", r"\)"), (r"\[", r"\]")):
            if len(text) > len(left) + len(right) and text.startswith(left) and text.endswith(right):
                text = text[len(left):-len(right)].strip()
                break
        else:
            box = _BOX.match(text)
            if not box:
                break
            unboxed = _unbox(text, box.end())
            if unboxed is None:
                return None
            text = unboxed.strip()
    if not text or len(text) > 128:
        return None
    if _GROUPED.fullmatch(text):
        text = text.replace(",", "")
    try:
        if match := _DECIMAL.fullmatch(text):
            exponent = int(match[1] or "0")
            return Fraction(text) if abs(exponent) <= 128 else None
        if match := _SLASH.fullmatch(text):
            return Fraction(int(match[1]), int(match[2]))
        if match := _LATEX.fullmatch(text) or _LATEX_SHORT.fullmatch(text):
            value = Fraction(int(match[2]), int(match[3]))
            return -value if match[1] == "-" else value
    except ZeroDivisionError:
        return None
    return None


def final_surface(response: str) -> str | None:
    text = response.rstrip()
    if not text:
        return None
    if text.endswith((".", "。")):
        text = text[:-1].rstrip()
    if not text:
        return None
    last = text.splitlines()[-1].strip()
    if marker := _MARKER.fullmatch(last):
        return marker[1].strip()
    if tag := _TAG.search(text):
        return tag[1].strip()
    for closing in (r"\]", r"\)", "$$", "$"):
        if text.endswith(closing):
            text = text[:-len(closing)].rstrip()
            break
    if not text:
        return None
    last = text.splitlines()[-1].strip()
    for box in _BOX.finditer(last):
        if (surface := _unbox(last, box.end())) is not None:
            return surface.strip()
    return None


def compute_score(data_source, solution_str, ground_truth, extra_info=None, **kwargs):
    if data_source != "qwen3_mopd/math":
        raise ValueError(f"unsupported reward data source: {data_source}")
    surface = final_surface(solution_str)
    expected, predicted = exact_rational(ground_truth), exact_rational(surface)
    correct = float(expected is not None and predicted == expected)
    return {"score": correct, "correct": correct, "answer_extracted": float(surface is not None)}
