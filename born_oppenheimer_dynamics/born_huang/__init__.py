"""Explicit electronic-channel dynamics for H2+."""

from .interface import BornHuangDiatomic
from .result import BornHuangResult, BornHuangSnapshot
from .transitions import franck_condon_factors, transition_strengths

__all__ = [
    "BornHuangDiatomic",
    "BornHuangResult",
    "BornHuangSnapshot",
    "franck_condon_factors",
    "transition_strengths",
]
