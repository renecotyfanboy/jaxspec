"""The base class of the nodes of a graph, and the generic nodes that every graph uses:
parameters, values, factors, matrices, reprojections and outputs."""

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

    `apply` receives a dictionary ``{label: value}``, with one value for each contribution
    that goes through the node, the space of each value as ``{label: space}``, and the
    parameters of the node as keyword arguments. It returns a dictionary with the same
    labels. By default, the values are unchanged.

    `space` is the space on which the node takes its input: an energy grid, channels or
    groups. When `space` is None, the node works on any space, and takes its input on the
    space of the node after it. A `source` node starts contributions: no contribution flows
    into it.

    The other attributes are used by `fuse` and `evaluate`:

    - `linear`: the contributions can be summed before the node.
    - `scalar`: the node multiplies its input by a single number.
    - `operator`: the node as a fixed linear map.
    - `key`: identifies what the node computes.

    The arrays held by a node are passed to compiled code as arguments (see
    `jaxspec.graph.walk.arrays`).
    """

    space: Any = eqx.field(static=True, default=None, kw_only=True)

    scalar: ClassVar[bool] = False
    source: ClassVar[bool] = False
    linear: ClassVar[bool] = False
    #: Whether compiled code receives the arrays of the node: an output does nothing with
    #: its own (an observation holds its counts and the nodes of its path).
    traced: ClassVar[bool] = True

    @property
    def frame(self) -> str | None:
        """The frame in which the drawings put the node (its spectral model), or None."""
        return None

    def needs(self, space):
        """The space on which the node needs its input, to give its output on `space`."""
        return space if self.space is None else self.space

    def output(self, space):
        """The space of the output, for an input on `space`."""
        return space

    def operator(self):
        """The node as a fixed linear map: a vector (the diagonal of a matrix) or a scipy
        matrix. It is None when the node is not a fixed linear map, for instance when a
        parameter feeds it."""
        return None

    def key(self):
        """Two nodes with the same key compute the same thing. By default, the key is the node
        itself."""
        return self

    def apply(self, flows: dict, spaces: dict, **params) -> dict:
        return dict(flows)


class ParamNode(Node):
    """A parameter in the graph. It is named ``<node>.<argument>``, after the first node that
    it feeds. `evaluate` looks for its value under this name, and uses the value of its
    `Param` when no value is given."""

    param: Param = eqx.field(static=True)

    def __init__(self, name: str, param: Param):
        self.name, self.param, self.space = name, param, None

    def parameters(self) -> dict[str, Param]:
        return {}


class Values(Node):
    """A source that returns the value of its parameter unchanged, on its own space. It is
    used for instance for the counts per group of a background, which can be fixed or free."""

    values: Param = param(None)

    source = True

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
    """A node that multiplies each contribution by `factor`: an effective area, an exposure
    or a ratio.

    The factor is a fixed value or a `Param`. An array is defined on `space`, and a number
    works on any space. In a lot, the leading axes of the factor give one factor per
    element: a vector for each element (an effective area), a number for each element when
    the last axis has length 1 (an exposure), or a `Param` with `dims`.
    """

    factor: Any

    linear = True

    def __init__(self, name: str, factor: Any = 1.0, space: Any = None):
        self.name, self.space = name, space
        self.factor = factor if isinstance(factor, Param) else np.asarray(factor, dtype=float)

    @property
    def scalar(self) -> bool:
        # One number per spectrum: it commutes with the nodes acting on the spectral axis.
        if isinstance(self.factor, Param):
            return self.factor.shape[len(self.factor.dims) :] == ()
        return np.shape(self.factor)[-1:] in ((), (1,))

    def operator(self):
        # A factor with leading axes, one per element of a lot, is no matrix of a product.
        if isinstance(self.factor, Param) or np.ndim(self.factor) > 1:
            return None
        return self.factor

    def apply(self, flows: dict, spaces: dict, factor=None) -> dict:
        if factor is None:
            factor = self.factor
        elif isinstance(self.factor, Param) and jnp.ndim(factor) == len(self.factor.dims) > 0:
            factor = factor[..., None]  # a number per element multiplies its spectrum
        return {label: factor * x for label, x in flows.items()}


class MatrixNode(Node):
    """A node that applies a fixed matrix, from `space` to `output_space`: a redistribution
    matrix, a grouping matrix, or a product built by `fuse`. The node multiplies all the
    contributions that go through it in a single product.

    The evaluation uses a dense copy of the matrix. With ``dense=False``, this copy is not
    made. This option is meant for a matrix that `fuse` will fold into a product anyway,
    such as an RMF or a grouping: the dense copy of a calorimeter matrix takes tens of GB.
    """

    matrix: np.ndarray | None  # dense, for the evaluation
    output_space: Any = eqx.field(static=True)
    sparse: Any = eqx.field(static=True)  # the same matrix on the host, for the fusion
    content: tuple = eqx.field(static=True)

    linear = True

    def __init__(
        self,
        name: str,
        matrix: Any,
        space: Any = None,
        output_space: Any = None,
        *,
        dense: bool = True,
    ):
        self.name, self.space, self.output_space = name, space, output_space
        sparse = scipy.sparse.csr_array(matrix)
        sparse.sum_duplicates()
        sparse.eliminate_zeros()
        # shortcut: the precision is read here (the dense copy, the key); read it at evaluation
        # if x64 may come after loading
        dtype = jax.dtypes.canonicalize_dtype(np.float64)
        # The dense copy at the precision JAX computes with: in single precision, half the
        # memory of a double one, which the evaluated graph would keep.
        self.sparse, self.matrix = sparse, sparse.astype(dtype).toarray() if dense else None
        # Matrices of the same content compute the same thing: observations grouped alike
        # share their grouping. The content is what JAX computes with: the values at its
        # precision, the indices whatever their dtype (scipy keeps int64 indices given as
        # such, and takes int32 ones from a dense matrix).
        values = sparse.data.astype(dtype)
        parts = (sparse.indptr.astype(np.int64), sparse.indices.astype(np.int64), values)
        self.content = (
            sparse.shape,
            hashlib.sha1(b"".join(p.tobytes() for p in parts)).hexdigest(),
        )

    def output(self, space):
        return self.output_space

    def operator(self):
        return self.sparse

    def key(self):
        return self.content

    def apply(self, flows: dict, spaces: dict, **params) -> dict:
        # {label: self.matrix @ x} in a single product, so the matrix is read once: the rows of
        # every contribution (a spectrum alone, or those of a lot, whatever its leading axes)
        # are joined, multiplied, then split back to their shapes.
        #
        # On CPU the side of the matrix sets the speed, and XLA chooses it, not this code: it
        # folds the transposes below into the product wherever they touch it.
        # - One spectrum: a matrix-vector product.
        # - Several contributions: `split` stands between the product and the transposes, so
        #   the matrix stays on the left (matrix @ rows.T), ~2.5x faster than rows @ matrix.T
        #   for a few rows. Do not transpose the product before the split: XLA would fold it
        #   and put the matrix on the right.
        # - One lot alone: nothing to split, the transposes fold, the product is
        #   rows @ matrix.T: the faster side beyond ~32 rows, slower for a lot of a few.
        # A lot joined with other contributions keeps the matrix on the left (~1.5x slower
        # than the right for 100 rows). Neither side copies the matrix: the optimised HLO
        # (jax 0.9, CPU) of these four cases (one spectrum, three spectra, a lot of 10 or
        # 100 rows, a lot of 10 with a spectrum) holds one dot on the matrix parameter, with
        # contracting dims instead of a transpose; only the small product is transposed.
        rows = [jnp.reshape(x, (-1, jnp.shape(x)[-1])) for x in flows.values()]
        product = jnp.tensordot(self.matrix, jnp.concatenate(rows), axes=([1], [-1]))
        parts = jnp.split(product, np.cumsum([len(r) for r in rows])[:-1], axis=1)
        return {
            label: part.T.reshape(jnp.shape(x)[:-1] + (len(part),))
            for (label, x), part in zip(flows.items(), parts)
        }


class Reprojection(Node):
    """A node that moves a binned flux from the bins of `space` onto the bins of `target`.
    Each bin of `target` receives a share of the flux of every bin of `space` that it
    overlaps: the fraction of this source bin that lies inside the target bin. `resolve`
    adds this node between two nodes that work on different grids."""

    target: EnergyGrid = eqx.field(static=True)
    rows: np.ndarray
    columns: np.ndarray
    shares: np.ndarray

    linear = True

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

    def apply(self, flows: dict, spaces: dict, **params) -> dict:
        def moved(x):  # on the last axis: the leading ones, those of a lot, are kept
            shared = jnp.moveaxis(self.shares * x[..., self.columns], -1, 0)
            summed = jax.ops.segment_sum(shared, self.rows, num_segments=len(self.target))
            return jnp.moveaxis(summed, 0, -1)

        return {label: moved(x) for label, x in flows.items()}


class DataNode(Node):
    """An output of the graph, defined on its space. `evaluate` returns the values that reach
    this node."""

    traced = False
    linear = True
    #: The leading axes of what reaches it, and their names: none for one observation,
    #: those of the lot for a lot.
    shape: ClassVar[tuple] = ()
    dims: ClassVar[tuple] = ()

    def __init__(self, name: str, space: Any):
        self.name, self.space = name, space
