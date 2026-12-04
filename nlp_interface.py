"""Handoff from recognized glosses to an optional text refiner."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from importlib import import_module


@dataclass(frozen=True)
class TextOutput:
    signs: tuple[str, ...]
    raw_text: str
    refined_english: str | None


def render_signs(signs: Sequence[str], refiner: Callable[[list[str]], str] | None = None) -> TextOutput:
    original = tuple(signs)
    english = refiner(list(original)) if refiner and original else None
    if english is not None and (not isinstance(english, str) or not english.strip()):
        raise ValueError("Refiner must return nonempty English text")
    return TextOutput(original, " ".join(original), english)


def load_refiner(specification):
    module, separator, function = specification.partition(":")
    if not separator or not module or not function:
        raise ValueError("Specify a refiner as module:function")
    refiner = getattr(import_module(module), function)
    if not callable(refiner):
        raise ValueError("The specified refiner must be callable")
    return refiner
