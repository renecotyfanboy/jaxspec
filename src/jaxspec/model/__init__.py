"""Spectral components, operators and spectral models.

Table models (``ATable``, ``MTable``, ``ETable``) are loaded from a file. They are defined
in [`jaxspec.model.tabulated`][jaxspec.model.tabulated].
"""

from ..graph.param import Param
from .abc import AdditiveComponent, ModelComponent, MultiplicativeComponent, OperatorComponent
from .additive import *
from .additive import __all__ as _additive
from .multiplicative import *
from .multiplicative import __all__ as _multiplicative
from .operators import *
from .operators import __all__ as _operators
from .spectral import SpectralModel

__all__ = [
    *_additive,
    *_multiplicative,
    *_operators,
    "AdditiveComponent",
    "ModelComponent",
    "MultiplicativeComponent",
    "OperatorComponent",
    "Param",
    "SpectralModel",
]
