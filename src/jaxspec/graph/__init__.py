"""A graph of nodes walked by flows: the engine below spectral models and forward models.

Each node receives one value per contribution going through it, ``{label: value}``, and
returns the same labels. `resolve` places the reprojections between energy grids,
`fuse` multiplies the fixed linear nodes ahead of time, and `evaluate` walks the result.
"""

from .fuse import fuse
from .node import DataNode, DiagonalNode, MatrixNode, Node, ParamNode, Reprojection, Values
from .param import Param, Parametrised, param, param_set, to_param
from .space import Channels, EnergyBins, EnergyGrid, LogGrid, log_grid
from .walk import arrays, connect, evaluate, labels, parameter_nodes, path_of, plan, resolve

__all__ = [
    "Channels",
    "DataNode",
    "DiagonalNode",
    "EnergyBins",
    "EnergyGrid",
    "LogGrid",
    "MatrixNode",
    "Node",
    "Param",
    "ParamNode",
    "Parametrised",
    "Reprojection",
    "Values",
    "arrays",
    "connect",
    "evaluate",
    "fuse",
    "labels",
    "log_grid",
    "param",
    "param_set",
    "parameter_nodes",
    "path_of",
    "plan",
    "resolve",
    "to_param",
]
