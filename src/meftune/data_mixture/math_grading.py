"""Dataset-owned Math-Verify protocol for short symbolic answers and saved completions."""

import re
from dataclasses import dataclass
from functools import lru_cache
from importlib.metadata import version

from meftune.configuration.schema import DatasetConfig

VERSION = "0.9.0"


@dataclass
class MathConfig(DatasetConfig):
    verifier_version: str = VERSION
    extraction: str = "final_math_v1"


@lru_cache(maxsize=1)
def installed_version():
    return version("math-verify")


def require_protocol(settings):
    if settings.verifier_version != installed_version() or settings.extraction != "final_math_v1":
        raise ValueError("Math-Verify version or extraction protocol does not match the dataset config")


def parse_answer(value):
    from math_verify import LatexExtractionConfig, parse

    text = value.strip().removesuffix(".").rstrip()
    for opening, closing in (("$$", "$$"), ("$", "$"), (r"\[", r"\]"), (r"\(", r"\)")):
        if text.startswith(opening):
            if not text.endswith(closing) or len(text) <= len(opening) + len(closing):
                return []
            text = text[len(opening) : -len(closing)].strip()
            break
    if text.startswith(r"\boxed{"):
        depth = 0
        for i, char in enumerate(text[len(r"\boxed") :], start=len(r"\boxed")):
            depth += (char == "{") - (char == "}")
            if depth == 0:
                if i != len(text) - 1:
                    return []
                break
        if depth:
            return []
        text = text[len(r"\boxed{") : -1].strip()
    # Limit undelimited references and final answers to one mathematical expression.
    # Otherwise arbitrary prose can become a product of variables, or match an earlier number.
    words = re.sub(r"\\[a-zA-Z]+", " ", text)
    if not text or "$" in text or r"\[" in text or r"\]" in text or re.search(r"[a-zA-Z]{3,}", words):
        return []
    text = "$" + text + "$"
    return parse(
        text,
        extraction_config=[LatexExtractionConfig()],
        fallback_mode="no_fallback",
        extraction_mode="first_match",
    )


@lru_cache(maxsize=4096)
def parse_reference(value):
    return parse_answer(value)


def valid_reference(value):
    return (
        isinstance(value, (str, float, int))
        and not isinstance(value, bool)
        and bool(parse_reference(str(value)))
    )


def final_answer(completion):
    # Prefer the last explicit answer. Never give credit for an intermediate number in a reasoning trace.
    answer = completion.rsplit("</think>", 1)[-1].strip()
    if "<think>" in answer:
        return []
    answer = re.split(r"(?:\b(?:final\s+)?answer\s*(?:is\b|:)|####)\s*", answer, flags=re.IGNORECASE)[-1].strip()
    if r"\boxed{" in answer:
        answer = answer[answer.rindex(r"\boxed{") :].rstrip().removesuffix(".").rstrip()
        for closing in (r"\]", r"\)", "$$", "$"):
            if answer.endswith(closing):
                answer = answer[: -len(closing)].rstrip()
                break
    return parse_answer(answer)


class MathGrading:
    grading_spec = "final_math_v1"

    def reference_valid(self, verifier):
        require_protocol(self.settings)
        return valid_reference(verifier.get("expected_answer"))

    def evaluate(self, records):
        from math_verify import verify

        require_protocol(self.settings)
        results = []
        for record in records:
            gold = record.verifier.get("expected_answer")
            if not valid_reference(gold):
                results.append(record.result("invalid_reference", {}))
                continue
            prediction = final_answer(record.completion)
            correct = bool(prediction) and verify(parse_reference(str(gold)), prediction)
            results.append(
                record.result(
                    "scored" if prediction else "unparseable_prediction", {"accuracy": float(correct)}
                )
            )
        return results
