"""The graph engine used by spectral models and forward models.

A model is a graph of nodes walked by flows. Each node receives one value for each
contribution that goes through it, as a dictionary ``{label: value}``, and returns a
dictionary with the same labels. `resolve` adds the reprojections between nodes that work
on different energy grids, `fuse` multiplies the fixed linear nodes together before the
evaluation, and `evaluate` walks the resulting graph.
"""

from .fuse import fuse
from .node import DataNode, DiagonalNode, MatrixNode, Node, ParamNode, Reprojection, Values
from .param import Param, Parametrised, param, param_set, to_param
from .space import Channels, EnergyBins, EnergyGrid, LogGrid, extended, log_grid
from .walk import arrays, connect, evaluate, parameter_nodes, paths, plan, resolve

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
    "extended",
    "fuse",
    "log_grid",
    "param",
    "param_set",
    "parameter_nodes",
    "paths",
    "plan",
    "resolve",
    "to_param",
]
