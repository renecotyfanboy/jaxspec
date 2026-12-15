"""Interactive treescope figures of the spectra and response matrices that nodes hold.

These figures are arrayviz renderings, like the figures that treescope makes for arrays.
They can be zoomed, and hovering or clicking a cell shows its value and its energies.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from treescope import rendering_parts

_BLUE, _WHITE = (31, 119, 180), (255, 255, 255)


def spectrum(values, e_low, e_high, what: str, unit: str, *, mean=False, size=128, levels=96):
    """A step plot of ``values`` per energy bin, on a log scale and in increasing energy. The
    plot is drawn as the outline of a histogram. The function returns ``None`` if no value
    is positive.

    When there are more than ``size`` bins, consecutive bins are gathered between
    log-spaced energies. Their values are summed, or averaged with ``mean``. The values
    that are not positive lie on a separate row at the bottom. Each bin spans a few
    columns, so that the line is thinner than a bin.
    """
    import treescope

    order = np.argsort(e_low)  # gratings list their channels from high to low energy
    values = np.asarray(values, dtype=np.float64)[order]
    e_low, e_high = e_low[order], e_high[order]
    caption = f"{what} [{unit}], log scale"
    if values.size > size:
        blocks = _log_blocks(e_high, size)
        values = np.bincount(blocks, weights=values) / (np.bincount(blocks) if mean else 1)
        e_low, e_high = _block_bounds(blocks, e_low, e_high)
        caption += f", {'averaged' if mean else 'summed'} over {values.size} blocks of bins"
    positive = values > 0
    if not positive.any():
        return None

    # The row of each bin, on ``levels`` log-spaced rows from the highest value down; the
    # values that are not positive go one row lower.
    logs = np.log10(values, where=positive, out=np.zeros_like(values))
    top, bottom = logs[positive].max(), logs[positive].min()
    step = (top - bottom) / (levels - 1) or 1.0
    logs[~positive] = bottom - step
    rows = np.rint((top - logs) / step).astype(int)
    heights = [f"≈ {10 ** (top - row * step):.3g} {unit}" for row in range(rows.max() + 1)]
    if not positive.all():
        heights[-1] = f"≤ 0 {unit}"

    n = values.size
    bins, outline = _step(rows, len(heights), width=round(300 / n))  # ~600 px wide
    # Every cell holds its bin number, from 1 on the outline and from n + 1 around it, so
    # that hovering anywhere in a column names its bin.
    image = np.where(outline, 1, 1 + n) + bins
    energies = _energies(e_low, e_high)
    labels = [f"{v:.4g} {unit}, {e}" for v, e in zip(values, energies)]
    figure = treescope.render_array(
        image,
        continuous=False,
        colormap=[_WHITE] + [_BLUE] * n + [_WHITE] * n,
        value_item_labels=dict(enumerate(labels * 2, start=1)),
        axis_item_labels={0: heights, 1: [energies[b] for b in bins]},
        axis_labels={0: what, 1: "energy"},
        pixels_per_cell=2,
    )
    return _captioned(caption, figure)


def blocks(entries, e_low, e_high, c_low, c_high, size: int):
    """The mean of a sparse ``(channels, energies)`` matrix over blocks of consecutive
    channels and energy bins. The blocks are cut at ``size`` log-spaced energies, and the
    blocks of channels are in increasing energy. The function also returns the energies
    that each block spans: ``(mean, (e_low, e_high), (c_low, c_high))``.
    """
    entries = entries.tocoo()
    rows, cols = _log_blocks(c_high, size), _log_blocks(e_high, size)
    shape = (rows.max() + 1, cols.max() + 1)
    summed = np.bincount(
        rows[entries.row] * shape[1] + cols[entries.col],
        weights=entries.data,
        minlength=shape[0] * shape[1],
    ).reshape(shape)
    mean = summed / np.outer(np.bincount(rows), np.bincount(cols))
    return mean, _block_bounds(cols, e_low, e_high), _block_bounds(rows, c_low, c_high)


def matrix(entries, e_low, e_high, c_low, c_high, *, size=128):
    """A figure of the log10 of a sparse ``(channels, energies)`` matrix. The matrix is
    averaged over blocks of consecutive channels and energy bins, cut at ``size``
    log-spaced energies. The function returns ``None`` if the matrix is empty."""
    import treescope

    mean, energies, channels = blocks(entries, e_low, e_high, c_low, c_high, size)
    with np.errstate(divide="ignore"):
        # Highest channels first, so that channel energy increases upwards.
        log = np.log10(mean)[::-1]
    finite = np.isfinite(log)
    if not finite.any():
        return None

    top = log[finite].max()
    figure = treescope.render_array(
        log,
        valid_mask=finite,
        continuous=True,
        around_zero=False,
        vmin=top - 6,
        vmax=top,
        axis_item_labels={0: _energies(*channels)[::-1], 1: _energies(*energies)},
        axis_labels={0: "channel energy", 1: "photon energy"},
        pixels_per_cell=3,
    )
    caption = "log10 of the matrix, averaged over blocks of channels and energy bins"
    return _captioned(caption, figure)


def _step(rows, n_rows, width):
    """The outline of a histogram. Bin ``i`` of the histogram lies on row ``rows[i]`` (row 0
    is at the top) and spans ``width`` columns. The function returns
    ``(bin of each column, cells of the outline)``.

    The first column of a bin joins this bin to the previous one, and the outline goes down
    to the bottom row at both ends.
    """
    bins = np.arange(rows.size * width) // width
    level = rows[bins]
    first = np.arange(bins.size) % width == 0
    before = np.where(first, np.append(n_rows - 1, rows[:-1])[bins], level)
    height = np.arange(n_rows)[:, None]
    outline = (height >= np.minimum(before, level)) & (height <= np.maximum(before, level))
    outline[rows[-1] :, -1] = True
    return bins, outline


def _log_blocks(e_high, size: int) -> np.ndarray:
    """The block of each bin, numbered from 0. A block gathers the consecutive bins that lie
    between two of the ``size`` log-spaced energies, and no block is empty."""
    cuts = np.geomspace(e_high[e_high > 0].min(), e_high.max(), size)
    return np.unique(np.searchsorted(cuts, e_high), return_inverse=True)[1]


def _block_bounds(blocks, e_low, e_high):
    """The energies each block spans, whatever the order of its bins."""
    low, high = np.full(blocks.max() + 1, np.inf), np.full(blocks.max() + 1, -np.inf)
    np.minimum.at(low, blocks, e_low)
    np.maximum.at(high, blocks, e_high)
    return low, high


def _energies(e_low, e_high) -> list[str]:
    return [f"{low:.4g}–{high:.4g} keV" for low, high in zip(e_low, e_high)]


def _captioned(caption: str, figure) -> rendering_parts.RenderableTreePart:
    from treescope import figures, rendering_parts

    return rendering_parts.on_separate_lines(
        [
            rendering_parts.comment_color(rendering_parts.text(f"# {caption}")),
            figures.treescope_part_from_display_object(figure),
        ]
    )
