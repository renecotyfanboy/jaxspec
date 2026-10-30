"""Spectral components, operators and spectral models.

Table models (``ATable``, ``MTable``, ``ETable``) need a file and live in
[`jaxspec.model.tabulated`][jaxspec.model.tabulated].
"""

from ..graph.param import Param
from .abc import AdditiveComponent, ConvolutionComponent, ModelComponent, MultiplicativeComponent
from .additive import *
from .additive import __all__ as _additive
from .convolution import *
from .convolution import __all__ as _convolution
from .multiplicative import *
from .multiplicative import __all__ as _multiplicative
from .spectral import SpectralModel

__all__ = [
    *_additive,
    *_multiplicative,
    *_convolution,
    "AdditiveComponent",
    "ConvolutionComponent",
    "ModelComponent",
    "MultiplicativeComponent",
    "Param",
    "SpectralModel",
]
