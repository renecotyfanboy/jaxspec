"""Instrument effects, which alter a response, and the multiplicative Scale node."""

from __future__ import annotations

import equinox as eqx
import jax.numpy as jnp
import numpy as np

from .node import MODEL, Node, Param, param


class InstrumentEffect(Node):
    """How an instrument departs from its nominal response.

    An effect is placed in an [`Instrument`][jaxspec.forward.response.Instrument] and
    redefines one or more of the methods below, each acting on one step of the response:
    [`shift`][jaxspec.model.instrument.InstrumentEffect.shift] (the energies the model is
    evaluated at), [`gain`][jaxspec.model.instrument.InstrumentEffect.gain] (a factor per
    energy bin), [`rate`][jaxspec.model.instrument.InstrumentEffect.rate] (the rate
    reaching the detector, after the effective area),
    [`redistribution`][jaxspec.model.instrument.InstrumentEffect.redistribution] (the
    redistribution matrix) and
    [`channels`][jaxspec.model.instrument.InstrumentEffect.channels] (the rate per
    channel). Parameters are declared as for components, and their values are given to
    the methods as keyword arguments.

    ```python
    class Tilt(InstrumentEffect):
        dgamma: Param = param(0.0)

        def gain(self, energy, *, dgamma):
            return energy**-dgamma
    ```
    """

    def output_space(self, space):
        raise TypeError(
            f"{self.name or type(self).__name__} is an instrument effect: place it in an "
            "Instrument, e.g. Instrument(obs.response, effect)."
        )

    def shift(self, energy, **values):
        """The energies the model is evaluated at, for the bounds ``energy`` of the bins.

        It must act on each energy on its own and keep their order, so that contiguous
        bins stay contiguous. The result is clipped at 1e-6 keV.
        """
        return energy

    def gain(self, energy, **values):
        """The factor applied to the flux in each energy bin of the response, given the
        middle ``energy`` of the bins. The factor is clipped at 0."""
        return 1.0

    def rate(self, rate, e_low, e_high, **values):
        """The rate per energy bin that the detector records, from the ``rate`` per energy
        bin reaching it (after the effective area), on the bins ``[e_low, e_high]``.

        It may be non-linear: everything entering the instrument for one observation is
        summed first. It needs a response with an ARF.
        """
        return rate

    def redistribution(self, matrix, **values):
        """The redistribution matrix, ``(n_channels, n_energies)``, used instead of the
        (dense) ``matrix`` of the RMF."""
        return matrix

    def channels(self, rate, **values):
        """The rate per channel, from the ``rate`` per channel of the redistribution."""
        return rate


def redefines(effect: InstrumentEffect, method: str) -> bool:
    """Whether the class of ``effect`` redefines the ``InstrumentEffect`` method ``method``."""
    return getattr(type(effect), method) is not getattr(InstrumentEffect, method)


class ConstantShift(InstrumentEffect):
    """An energy shift, constant across the spectrum.

    Energy bin ``[E_low, E_high]`` of the response receives the model integrated over
    ``[E_low + offset, E_high + offset]``, clipped at 1e-6 keV.

    Attributes:
        offset: The shift, in keV.
    """

    offset: Param = param(0.0)

    def shift(self, energy, *, offset):
        return energy + offset


class ConstantGain(InstrumentEffect):
    """A factor on the flux, constant across the spectrum, e.g. a cross-calibration
    constant. It is clipped at 0.

    Attributes:
        factor: The factor.
    """

    factor: Param = param(1.0)

    def gain(self, energy, *, factor):
        return factor


class Pileup(InstrumentEffect):
    """Photon pile-up in a CCD frame ([Davis 2001](https://iopscience.iop.org/article/10.1086/323488/pdf)).

    The counterpart of the XSPEC
    [`pileup`](https://heasarc.gsfc.nasa.gov/docs/software/xspec/manual/XSmodelPileup.html)
    model: photons reaching the same detector region within one frame are recorded as one
    event, of their summed energy, or lost when the grade of the event is bad. It acts on
    the rate per energy bin after the effective area, before the redistribution, and sums
    first every source entering its instrument. The response grid must be uniform; events
    piled up above its top are lost.

    Pile-up is not linear in the flux: a brighter source does not give proportionally more
    counts, and the fluxes of the spectral model are the fluxes without pile-up. The
    extraction region should contain nearly all the point-spread function.

    Parameters:
        frame_time: The CCD frame time, in s (``EXPTIME`` keyword).
        frac_expo: The fraction of each frame the source is exposed, in ``(0, 1]``
            (``FRACEXPO`` keyword).
        num_regions: The number of regions the piled counts are spread over, 1 for a
            point source.
        g0: The grade correction for single photons.
        npiled: The largest number of photons piled up in one frame.

    Attributes:
        alpha: The grade migration: an event of ``p`` piled photons keeps a good grade with
            a probability proportional to ``alpha ** (p - 1)``.
        psf_frac: The fraction of the counts of the source that can pile up.
    """

    alpha: Param = param(0.5)
    psf_frac: Param = param(0.95)
    frame_time: float = eqx.field(static=True, kw_only=True)
    frac_expo: float = eqx.field(static=True, kw_only=True)
    num_regions: float = eqx.field(static=True, kw_only=True, default=1.0)
    g0: float = eqx.field(static=True, kw_only=True, default=1.0)
    npiled: int = eqx.field(
        static=True, kw_only=True, default=5, converter=lambda n: int(np.rint(n))
    )

    def rate(self, rate, e_low, e_high, *, alpha, psf_frac):
        # The grid is uniform and starts ``start`` bins above zero, so p photons of the bins
        # i_1..i_p sum to the bin i_1 + ... + i_p + (p - 1) * start. The convolutions are
        # zero-padded: what piles up above the top of the grid is lost.
        n = rate.shape[-1]
        start = int(np.rint(e_low[0] / (e_low[1] - e_low[0])))
        size = self.npiled * n

        exposed = rate * (psf_frac / self.num_regions / self.frac_expo)
        total = jnp.sum(exposed)
        # An empty spectrum piles up nothing; keep its gradients finite.
        safe_total = jnp.where(total > 0, total, 1.0)
        fft = jnp.fft.rfft(exposed / safe_total, n=size)

        piled, factor, power = exposed, 1.0, total  # one photon per frame
        for p in range(2, self.npiled + 1):
            offset = (p - 1) * start
            if offset >= n:
                break
            power = power * total
            convolved = jnp.clip(jnp.fft.irfft(fft**p, n=size)[: n - offset], min=0)
            factor = factor * alpha * self.frame_time / p
            piled = piled + factor * power * jnp.pad(convolved, (offset, 0))

        survival = jnp.exp(-self.frame_time * total / self.g0) * self.num_regions * self.frac_expo
        return piled * survival + rate * jnp.clip(1.0 - psf_frac, min=0)


class Scale(Node):
    """A multiplicative factor on whatever flows through it (clipped at 0).

    An exposure time, a per-channel background ratio or a factor on one path (a factor
    of an instrument is a [`ConstantGain`][jaxspec.model.instrument.ConstantGain]).
    Before the energy grid, or between two grids, the factor must be a scalar (one
    element). After the last grid of its path, an array factor multiplies the bins (or
    channels) it is placed on, one by one. A fixed factor placed after the grid is folded
    into the response matrix of the line.

    Attributes:
        factor: The factor: a number or an array (fixed), a distribution or a Param.
    """

    factor: Param = param(1.0)

    def output_space(self, space):
        value = self.factor.value
        if space is MODEL and np.size(value) != 1:
            raise TypeError(
                f"a factor before the energy grid must be a scalar; "
                f"{self.name or 'Scale'} has shape {np.shape(value)}."
            )
        return space
