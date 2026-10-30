"""Everything that has parameters: spectral components, instrument and background nodes.

Table models (``ATable``, ``MTable``, ``ETable``) need a file and live in
[`jaxspec.model.tabulated`][jaxspec.model.tabulated].
"""

from .abc import AdditiveComponent, ModelComponent, MultiplicativeComponent, SpectralModel
from .additive import *
from .additive import __all__ as _additive
from .background import Counts
from .instrument import ConstantGain, ConstantShift, InstrumentEffect, Pileup, Scale
from .multiplicative import *
from .multiplicative import __all__ as _multiplicative
from .node import Link, Node, Param

__all__ = [
    *_additive,
    *_multiplicative,
    "AdditiveComponent",
    "ConstantGain",
    "ConstantShift",
    "Counts",
    "InstrumentEffect",
    "Link",
    "ModelComponent",
    "MultiplicativeComponent",
    "Node",
    "Param",
    "Pileup",
    "Scale",
    "SpectralModel",
]
