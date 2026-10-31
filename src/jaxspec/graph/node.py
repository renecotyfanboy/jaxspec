"""The nodes of a graph, and the ones every graph uses: inputs, values, factors, matrices,
reprojections and outputs."""

from __future__ import annotations

import hashlib

from typing import Any, ClassVar

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import scipy.sparse

from . import _display
from .param import Param, Parametrised, param
from .space import Channels, EnergyGrid


class Node(Parametrised):
    """A node of a graph.

    `apply` receives one value per contribution going through the node, `{label: value}`,
    and the space each is on, `{label: space}`. It returns a dict of the same labels: by
    default it applies `f` to each value, like a `jax.tree.map` over the dict. The values
    of the parameters plugged into the node come as keyword arguments, by the name of the
    argument they feed.

    `space` is what the node imposes on what it receives: an energy grid, detector
    channels or groups. It is None for a node that works on any grid (a component, a
    factor), which then takes the space of the node after it. `needs` gives the space the
    node takes its input on when what it gives is needed on a space, and `output` the
    space of what it gives. A `source` starts contributions: nothing flows into it.

    For the fusion of fixed linear nodes, `operator` is the node as a fixed linear map on
    the host, when it is one; `scalar` tells whether it multiplies by a single number,
    which commutes with everything; `key` identifies what it computes. A `linear` node
    gives the sum of two values for their sum: contributions going through the same
    linear nodes to the same output are summed before them (see `evaluate`).

    The arrays a node holds (matrices, tables) are its array leaves: compiled code
    receives them as arguments (see `jaxspec.graph.walk.arrays`).
    """

    space: Any = eqx.field(static=True, default=None, kw_only=True)

    scalar: ClassVar[bool] = False
    source: ClassVar[bool] = False
    linear: ClassVar[bool] = False
    #: Whether compiled code receives the arrays of the node: an output does nothing with
    #: its own (an observation holds its counts and the nodes of its path).
    traced: ClassVar[bool] = True
    #: Whether the drawings frame the node with what it feeds: the parameters and the
    #: nodes of a spectral model stay outside.
    framed: ClassVar[bool] = True
    #: How the node is drawn: its graphviz shape and fill, and its mermaid brackets.
    style: ClassVar[tuple[str, str]] = ("box", "#eef0f3")
    brackets: ClassVar[tuple[str, str]] = ("(", ")")

    def needs(self, space):
        """The space of the input, when the output is needed on `space`: the node's own
        space, or `space` for a node that works on any grid."""
        return space if self.space is None else self.space

    def output(self, space):
        """The space of the output, for an input on `space`."""
        return space

    def operator(self):
        """The node as a linear map on the host, a vector (a diagonal) or a scipy matrix,
        or None when it is not a fixed linear map."""
        return None

    def key(self):
        """Two nodes of the same key compute the same thing: the node itself by default."""
        return self

    def f(self, x, **params):
        return x

    def apply(self, values: dict, spaces: dict, **params) -> dict:
        return {label: self.f(x, **params) for label, x in values.items()}


class ParamNode(Node):
    """An input of the graph: a parameter, named ``<node>.<argument>`` after the first node
    it feeds, and plugged into every node it feeds by the name of the argument. Its value
    is given to `evaluate` by this name, or is the value of its `Param`."""

    param: Param = eqx.field(static=True)

    framed = False
    style = ("ellipse", "#f4f4f4")
    brackets = ("([", "])")

    def __init__(self, name: str, param: Param):
        self.name, self.param, self.space = name, param, None

    def parameters(self) -> dict[str, Param]:
        return {}


class Values(Node):
    """A source of values on its space: what it gives is its parameter, fixed (an array) or
    free (a Param with a prior), e.g. counts per group of an observation."""

    values: Param = param(None)

    source = True
    style = ("box", "#fbe5d6")

    def __init__(self, name: str, values: Any, space: Any):
        self.name, self.space, self.values = name, space, values

    def apply(self, flows: dict, spaces: dict, *, values) -> dict:
        return {label: values for label in flows}

    def _treescope_figures(self):
        value, space = self.values.value, self.space
        if not isinstance(space, Channels) or np.shape(value) != (len(space),):
            return {}
        return {
            "values": lambda: _display.spectrum(
                np.asarray(value, dtype=float), space.e_min, space.e_max, self.name, ""
            )
        }


class DiagonalNode(Node):
    """Multiplies what goes through it: an effective area, an exposure, a ratio. An array
    factor is given on `space`; a single number works on any space. The factor is fixed,
    or a `Param`, whose value comes from the parameter node plugged into `factor`."""

    factor: Any

    linear = True
    style = ("box", "#e2f0d9")

    def __init__(self, name: str, factor: Any = 1.0, space: Any = None):
        self.name, self.space = name, space
        self.factor = factor if isinstance(factor, Param) else np.asarray(factor, dtype=float)

    @property
    def scalar(self) -> bool:
        shape = self.factor.shape if isinstance(self.factor, Param) else np.shape(self.factor)
        return shape == ()

    def operator(self):
        return None if isinstance(self.factor, Param) else self.factor

    def f(self, x, factor=None):
        return (self.factor if factor is None else factor) * x


class MatrixNode(Node):
    """A fixed matrix from `space` to `output_space`, dense or scipy sparse: a
    redistribution (energy grid to channels), a grouping (channels to groups), or their
    product formed by `fuse`. The contributions going through it are stacked and
    multiplied at once."""

    matrix: np.ndarray  # dense, for the evaluation
    output_space: Any = eqx.field(static=True)
    sparse: Any = eqx.field(static=True)  # the same matrix on the host, for the fusion
    content: tuple = eqx.field(static=True)

    linear = True
    style = ("box", "#e6e1f5")

    def __init__(self, name: str, matrix: Any, space: Any = None, output_space: Any = None):
        self.name, self.space, self.output_space = name, space, output_space
        sparse = scipy.sparse.csr_array(matrix)
        sparse.sum_duplicates()
        sparse.eliminate_zeros()
        self.sparse, self.matrix = sparse, sparse.toarray()
        # Matrices of the same content compute the same thing: observations grouped alike
        # share their grouping.
        data = b"".join(part.tobytes() for part in (sparse.indptr, sparse.indices, sparse.data))
        self.content = (sparse.shape, hashlib.sha1(data).hexdigest())

    def output(self, space):
        return self.output_space

    def operator(self):
        return self.sparse

    def key(self):
        return self.content

    def f(self, x, **params):
        return self.matrix @ x

    def apply(self, values: dict, spaces: dict, **params) -> dict:
        # {label: self.f(x)}, with every contribution in a single product. The matrix stays
        # on the left: with its transpose, XLA copies it at every call.
        if not values:
            return {}
        stacked = jnp.stack(list(values.values()))  # (contributions, ..., n_in)
        product = jnp.tensordot(self.matrix, stacked, axes=([1], [-1]))
        return dict(zip(values, jnp.unstack(jnp.moveaxis(product, 0, -1))))


class Reprojection(Node):
    """A flux moved from the bins of `space` onto those of `target`: each source bin gives
    each target bin the fraction of it inside. A fixed linear map, kept as its non-zero
    entries, the bins that overlap: a grid in ln E has tens of thousands of bins.
    `resolve` places it where a node needs another grid than the one it receives."""

    target: EnergyGrid = eqx.field(static=True)
    rows: np.ndarray
    columns: np.ndarray
    shares: np.ndarray

    linear = True
    style = ("box", "#f6e3ef")

    def __init__(self, space: EnergyGrid, target: EnergyGrid, name: str = "reprojection"):
        self.name, self.space, self.target = name, space, target
        # The source bins overlapping each target bin, and the fraction of each inside it.
        first = np.searchsorted(space.e_high, target.e_low, side="right")
        count = np.maximum(np.searchsorted(space.e_low, target.e_high) - first, 0)
        rows = np.repeat(np.arange(len(target)), count)
        columns = np.repeat(first - np.cumsum(count) + count, count) + np.arange(count.sum())
        overlap = np.minimum(target.e_high[rows], space.e_high[columns]) - np.maximum(
            target.e_low[rows], space.e_low[columns]
        )
        self.rows, self.columns = rows, columns
        self.shares = np.clip(overlap / (space.e_high[columns] - space.e_low[columns]), 0, 1)

    def output(self, space):
        return self.target

    def operator(self):
        shape = (len(self.target), len(self.space))
        return scipy.sparse.csr_array((self.shares, (self.rows, self.columns)), shape=shape)

    def key(self):
        return Reprojection, self.space, self.target

    def f(self, x, **params):
        moved = self.shares * x[self.columns]
        return jax.ops.segment_sum(moved, self.rows, num_segments=len(self.target))


class DataNode(Node):
    """An output of the graph, on its space: `evaluate` returns what reaches it."""

    traced = False
    linear = True
    style = ("cylinder", "#fff2c2")
    brackets = ("[(", ")]")

    def __init__(self, name: str, space: Any):
        self.name, self.space = name, space
