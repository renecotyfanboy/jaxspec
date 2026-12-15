# Frequently asked questions

## How can I load multiple spectra to fit ?

Simply add each observation to the same [`Model`][jaxspec.forward.model.Model] with
`model.add(obs, src)`. Each call adds a path from your spectral model to the observation.

## Why should I use `jaxspec` over `xspec` or associated ?

We have taken great care to make `jaxspec` as easy to use as possible. It can be installed with `pip install jaxspec`
and that's it. It is also easy to use and provides well documented use cases. The default methods are fast yet robust
for inferring model parameters in most usecases. It is also easy to integrate with other software as it exposes the
likelihood function, so if you want to use your own methods and just need a forward model with instrument folding, we
provide a compilable and GPU friendly one that can also be used as your usual `numpy` function.

## How can I compare `jaxspec` and `xspec` fitting results ?

If you want to check that `jaxspec` gives correct values compared to `xspec`, you need to make sure that the results of
both solutions are comparable. To do this, make sure you do a blind fit with `xspec` and use `Cstat` as the fit statistic.
Also with `jaxspec`, make sure that you explicitly use a uniform prior for each of your parameters.

Beware that a few models deliberately depart from the `xspec` parameter conventions, so their fitted values are not
directly comparable. The multicolor disk models ([`Diskbb`][jaxspec.model._additive.disk.Diskbb] and
[`Diskpbb`][jaxspec.model._additive.disk.Diskpbb]) normalize by the photon flux over a band rather than by
$\cos i (r_{\text{in}}/d)^2$. Their `norm` is therefore the unabsorbed photon flux in the configured `flux_band`
(0.5--10 keV by default), and should not be compared directly with XSPEC's fitted normalization. The equivalent
XSPEC value is recorded for every draw as `norm_xspec`, in the inference data and in the chain, under the name
`derived.<model>.<component>.norm_xspec`.

## Should I fit with $\chi^2$ or C-stat ?

When it comes to define the fitting statistic, the question of either using $\chi^2$ or C-stat arises
pretty often. In a Bayesian approach, this is perfectly equivalent to assume either a Gaussian or a Poisson
likelihood for the data you are observing. As the acquisition of an X-ray spectrum is in practice a counting
process, it is natural to study it under a Poisson likelihood. However, in older times, the computation of
associated errors, goodness of fit and other stats was much simpler and faster using a Gaussian likelihood or
$\chi^2$ since most of the expression can be analytically derived. Moreover, the Poisson distribution in high counts
is well approximated by a Gaussian distribution when the rate is high enough ($\lambda \gtrsim 1000$). Since
most of the studied sources were bright enough, this was no issue, but we are now studying fainter sources. Most recent
publications on the subject agree that using the C-stat at all count rates is necessary to ensure an unbiased estimate
of the parameters.(e.g. [Kaastra, 2017](https://arxiv.org/abs/1707.09202) or
[Buchner & Boorman, 2023](https://arxiv.org/abs/2309.05705)).

![Cstat vs chi2](statics/cstat_vs_chi2.png){ width="250" align="left" }

This figure shows a comparison of true error on the parameters $(A, \Gamma)$ of a power-law recovered by fitting under
$\chi^2$ or C-statistic (Adapted from [Buchner & Boorman, 2023](https://arxiv.org/abs/2309.05705)) and highlights the
systematic biases that arise at low counts.

As we are working in a Bayesian framework, and not computing directly the
errors but rather getting samples of the posterior distributions of our parameters, using Poisson likelihood is not an
issue. The samples will be distributed accordingly to their intrinsic dispersions, in a representative way of the error
in the parameter space. Because of this, counts are always fitted with a Poisson likelihood, which is equivalent to
fit under C-stat.

However, some spectra are not made of counts. This is the case for a pulsed spectrum measured from a light curve, or
for a spectrum whose background was already subtracted. The files of such spectra give the error of each channel in a
`STAT_ERR` column. In this case, the spectrum can be fitted with a Gaussian likelihood, which is equivalent to fit
under $\chi^2$:

```python
obs = Observation.from_file("pulsed.pha", likelihood="gaussian")
```

Such a spectrum can be fitted together with spectra made of counts. After the fit, `result.statistic.of(obs)` returns
the C-statistic for an observation made of counts, and the $\chi^2$ for a spectrum with errors.

## Redshift

### How can I add a redshift to a component ?

Every additive and multiplicative component takes a `redshift` argument. The parameters of
the component then describe the source in its own frame. For instance, the `El` of a
[`Gauss`][jaxspec.model.additive.Gauss] is the energy of the line at rest, and the `nh` of a
`Tbabs` is the column density of an absorber in the host galaxy. jaxspec evaluates the
component at $E(1+z)$, and divides the flux of an additive component by $1+z$. This is the
convention of the redshifted models of XSPEC (`zpowerlw`, `zgauss`, `ztbabs`). As a
result, jaxspec has no `Zgauss` or `zTbabs`: use `Gauss(redshift=z)` and
`Tbabs(redshift=z)` instead.

The redshift is a parameter like the others: a number fixes it and a distribution frees it.
To give one redshift to several components, give them the same
[`Param`][jaxspec.graph.param.Param]. In this example, an AGN at the redshift $z$ emits a
power law and an iron line. Its host galaxy absorbs them at $z$, then our Galaxy absorbs
them at $z = 0$:

```python
import numpyro.distributions as dist

from jaxspec.model import Gauss, Param, Powerlaw, Tbabs

z = Param(0.05, prior=dist.Uniform(0.0, 0.1))
galaxy = Tbabs(nh=0.03)
host = Tbabs(nh=dist.Uniform(0.0, 10.0), redshift=z)
continuum = Powerlaw(alpha=dist.Uniform(0, 5), norm=dist.LogUniform(1e-5, 1e-2), redshift=z)
line = Gauss(El=6.4, sigma=0.05, norm=dist.LogUniform(1e-7, 1e-3), redshift=z)
source = (galaxy * host * (continuum + line)).named("agn")
```

The [`Zashift`][jaxspec.model.operators.Zashift] operator redshifts a whole expression, as
the `zashift` model of XSPEC. The `redshift` argument gives the same result, and is exact
on any energy grid: prefer it when you can give it to each component.

### How can I compute the luminosity of a redshifted component ?

The fit gives the spectrum as it is observed. The redshift of a component is already in
this spectrum: its energies are divided by $1+z$, and its flux by $1+z$. As a result,
`result.flux(e_min, e_max)` is the flux observed between `e_min` and `e_max`, and you do
not need to remove the redshift of the component.

[`luminosity`][jaxspec.result.FitResult.luminosity] computes $4 \pi D_L^2$ times the
energy flux observed in a band. Give it the redshift of the source: jaxspec computes the
luminosity distance $D_L$ from this redshift and from `cosmology` (Planck18 by default).
By default, the band is in the frame of the source. For instance,
`result.luminosity(2, 10, redshift=0.05)` is the luminosity emitted between 2 and 10 keV
at the source. To do so, jaxspec integrates the flux observed between $2/(1+z)$ and
$10/(1+z)$ keV, as the `lumin` command of XSPEC. With `frame="observer"`, jaxspec
integrates the band as given.

When the redshift is a parameter of the fit, give this parameter to `luminosity`. When
the parameter is free, each draw has its own distance and its own band, so the
luminosity includes the uncertainty on the redshift. When the parameter is fixed, jaxspec
uses its value.

The `model` argument selects the components of the luminosity. These components keep
their redshift and take their posterior values. In the example above, the unabsorbed
luminosity of the AGN and the luminosity of the line alone are:

```python
result.luminosity(2, 10, redshift=z, model=continuum + line)
result.luminosity(2, 10, redshift=z, model=line)
```

To add a luminosity to the posterior with `register=True`, name its model, e.g.
`model=(continuum + line).named("intrinsic")`.

Note that the luminosity depends only on the observed spectrum and on the redshift given
to `luminosity`. A power law with `redshift=z` and a power law without redshift fit the
same spectrum with different values of `norm`, and give the same luminosity. The redshift
of a component sets the meaning of its parameters: the energy of a line at rest, the
temperature of a plasma at the source, or the column density of an absorber in the host
galaxy.

A luminosity has a single distance. When a model contains sources at several redshifts,
compute the luminosity of each source apart, with its own components and its own redshift.
For a nearby source, give a `distance` instead of a redshift: jaxspec uses it as $D_L$
and does not shift the band.
