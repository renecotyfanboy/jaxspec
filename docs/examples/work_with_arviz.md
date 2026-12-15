<!-- Written from work_with_arviz.ipynb by scripts/render_notebooks.py: edit the notebook. -->

[:material-download:](work_with_arviz.ipynb){ .md-content__button .md-icon title="Download this notebook" download }

# Good practices for analysing MCMC results using `arviz`

Assessing the convergence of a set of MCMC chains is not an easy task in general. `jaxspec` provides a convenient way to analyse the results of a fit using the [`arviz`](https://python.arviz.org/en/stable/) library. This library provides powerful tools to explore Bayesian inference results, such as trace plots, pair plots, and summary statistics. Let's run some MCMCs!

```python
%%capture
# Hide the output of this cell
import numpyro

numpyro.enable_x64()
numpyro.set_platform("cpu")
numpyro.set_host_device_count(4)

import numpyro.distributions as dist
from jaxspec.fit import MCMCFitter
from jaxspec.forward import Model, load_example_observations
from jaxspec.model import Blackbodyrad, Powerlaw, Tbabs

spectral_model = (
    Tbabs(nh=dist.Uniform(0, 1))
    * (
        Powerlaw(alpha=dist.Uniform(1, 3), norm=dist.LogUniform(1e-5, 1e-3))
        + Blackbodyrad(kT=dist.Uniform(0, 2), norm=dist.LogUniform(1e-2, 1))
    )
).named("src")

model = Model()
model.add(load_example_observations("NGC7793_ULX4_PN")["PN"], spectral_model)

fitter = MCMCFitter(model)
```

```python
result_nuts = fitter.fit(
    num_chains=4,
    num_warmup=1000,
    num_samples=1000,
    sampler="nuts",
    mcmc_kwargs={"progress_bar": True},
)
```

/// html | div.result.nb-output

<div class="nb-widget">
Running chain 0: 100% <progress value="2000.0" max="2000.0"></progress>  2000/2000 [00:10&lt;00:00, 212.42it/s]
</div>

<div class="nb-widget">
Running chain 1: 100% <progress value="2000.0" max="2000.0"></progress>  2000/2000 [00:14&lt;00:00, 193.21it/s]
</div>

<div class="nb-widget">
Running chain 2: 100% <progress value="2000.0" max="2000.0"></progress>  2000/2000 [00:10&lt;00:00, 208.58it/s]
</div>

<div class="nb-widget">
Running chain 3: 100% <progress value="2000.0" max="2000.0"></progress>  2000/2000 [00:10&lt;00:00, 206.55it/s]
</div>
///

From the result object, you can access the `inference_data` attribute, which is an xarray [`DataTree`](https://docs.xarray.dev/en/stable/generated/xarray.DataTree.html). This is the format used by ArviZ, so you can use every `arviz` function to analyse the results of the fit.

```python
inference_data = result_nuts.inference_data
inference_data
```

/// html | div.result.nb-output

<div class="nb-html">
<div><svg style="position: absolute; width: 0; height: 0; overflow: hidden">
<defs>
<symbol id="icon-database" viewBox="0 0 32 32">
<path d="M16 0c-8.837 0-16 2.239-16 5v4c0 2.761 7.163 5 16 5s16-2.239 16-5v-4c0-2.761-7.163-5-16-5z"></path>
<path d="M16 17c-8.837 0-16-2.239-16-5v6c0 2.761 7.163 5 16 5s16-2.239 16-5v-6c0 2.761-7.163 5-16 5z"></path>
<path d="M16 26c-8.837 0-16-2.239-16-5v6c0 2.761 7.163 5 16 5s16-2.239 16-5v-6c0 2.761-7.163 5-16 5z"></path>
</symbol>
<symbol id="icon-file-text2" viewBox="0 0 32 32">
<path d="M28.681 7.159c-0.694-0.947-1.662-2.053-2.724-3.116s-2.169-2.030-3.116-2.724c-1.612-1.182-2.393-1.319-2.841-1.319h-15.5c-1.378 0-2.5 1.121-2.5 2.5v27c0 1.378 1.122 2.5 2.5 2.5h23c1.378 0 2.5-1.122 2.5-2.5v-19.5c0-0.448-0.137-1.23-1.319-2.841zM24.543 5.457c0.959 0.959 1.712 1.825 2.268 2.543h-4.811v-4.811c0.718 0.556 1.584 1.309 2.543 2.268zM28 29.5c0 0.271-0.229 0.5-0.5 0.5h-23c-0.271 0-0.5-0.229-0.5-0.5v-27c0-0.271 0.229-0.5 0.5-0.5 0 0 15.499-0 15.5 0v7c0 0.552 0.448 1 1 1h7v19.5z"></path>
<path d="M23 26h-14c-0.552 0-1-0.448-1-1s0.448-1 1-1h14c0.552 0 1 0.448 1 1s-0.448 1-1 1z"></path>
<path d="M23 22h-14c-0.552 0-1-0.448-1-1s0.448-1 1-1h14c0.552 0 1 0.448 1 1s-0.448 1-1 1z"></path>
<path d="M23 18h-14c-0.552 0-1-0.448-1-1s0.448-1 1-1h14c0.552 0 1 0.448 1 1s-0.448 1-1 1z"></path>
</symbol>
</defs>
</svg>
<style>/* CSS stylesheet for displaying xarray objects in notebooks */

:root {
  --xr-font-color0: var(
    --jp-content-font-color0,
    var(--pst-color-text-base rgba(0, 0, 0, 1))
  );
  --xr-font-color2: var(
    --jp-content-font-color2,
    var(--pst-color-text-base, rgba(0, 0, 0, 0.54))
  );
  --xr-font-color3: var(
    --jp-content-font-color3,
    var(--pst-color-text-base, rgba(0, 0, 0, 0.38))
  );
  --xr-border-color: var(
    --jp-border-color2,
    hsl(from var(--pst-color-on-background, white) h s calc(l - 10))
  );
  --xr-disabled-color: var(
    --jp-layout-color3,
    hsl(from var(--pst-color-on-background, white) h s calc(l - 40))
  );
  --xr-background-color: var(
    --jp-layout-color0,
    var(--pst-color-on-background, white)
  );
  --xr-background-color-row-even: var(
    --jp-layout-color1,
    hsl(from var(--pst-color-on-background, white) h s calc(l - 5))
  );
  --xr-background-color-row-odd: var(
    --jp-layout-color2,
    hsl(from var(--pst-color-on-background, white) h s calc(l - 15))
  );
}

html[theme="dark"],
html[data-theme="dark"],
body[data-theme="dark"],
body.vscode-dark {
  --xr-font-color0: var(
    --jp-content-font-color0,
    var(--pst-color-text-base, rgba(255, 255, 255, 1))
  );
  --xr-font-color2: var(
    --jp-content-font-color2,
    var(--pst-color-text-base, rgba(255, 255, 255, 0.54))
  );
  --xr-font-color3: var(
    --jp-content-font-color3,
    var(--pst-color-text-base, rgba(255, 255, 255, 0.38))
  );
  --xr-border-color: var(
    --jp-border-color2,
    hsl(from var(--pst-color-on-background, #111111) h s calc(l + 10))
  );
  --xr-disabled-color: var(
    --jp-layout-color3,
    hsl(from var(--pst-color-on-background, #111111) h s calc(l + 40))
  );
  --xr-background-color: var(
    --jp-layout-color0,
    var(--pst-color-on-background, #111111)
  );
  --xr-background-color-row-even: var(
    --jp-layout-color1,
    hsl(from var(--pst-color-on-background, #111111) h s calc(l + 5))
  );
  --xr-background-color-row-odd: var(
    --jp-layout-color2,
    hsl(from var(--pst-color-on-background, #111111) h s calc(l + 15))
  );
}

.xr-wrap {
  display: block !important;
  min-width: 300px;
  max-width: 700px;
  line-height: 1.6;
  padding-bottom: 4px;
}

.xr-text-repr-fallback {
  /* fallback to plain text repr when CSS is not injected (untrusted notebook) */
  display: none;
}

.xr-header {
  padding-top: 6px;
  padding-bottom: 6px;
}

.xr-header {
  border-bottom: solid 1px var(--xr-border-color);
  margin-bottom: 4px;
}

.xr-header > div,
.xr-header > ul {
  display: inline;
  margin-top: 0;
  margin-bottom: 0;
}

.xr-obj-type,
.xr-obj-name {
  margin-left: 2px;
  margin-right: 10px;
}

.xr-obj-type,
.xr-group-box-contents > label {
  color: var(--xr-font-color2);
  display: block;
}

.xr-sections {
  padding-left: 0 !important;
  display: grid;
  grid-template-columns: 150px auto auto 1fr 0 20px 0 20px;
  margin-block-start: 0;
  margin-block-end: 0;
}

.xr-section-item {
  display: contents;
}

.xr-section-item > input,
.xr-group-box-contents > input,
.xr-array-wrap > input {
  display: block;
  opacity: 0;
  height: 0;
  margin: 0;
}

.xr-section-item > input + label,
.xr-var-item > input + label {
  color: var(--xr-disabled-color);
}

.xr-section-item > input:enabled + label,
.xr-var-item > input:enabled + label,
.xr-array-wrap > input:enabled + label,
.xr-group-box-contents > input:enabled + label {
  cursor: pointer;
  color: var(--xr-font-color2);
}

.xr-section-item > input:focus-visible + label,
.xr-var-item > input:focus-visible + label,
.xr-array-wrap > input:focus-visible + label,
.xr-group-box-contents > input:focus-visible + label {
  outline: auto;
}

.xr-section-item > input:enabled + label:hover,
.xr-var-item > input:enabled + label:hover,
.xr-array-wrap > input:enabled + label:hover,
.xr-group-box-contents > input:enabled + label:hover {
  color: var(--xr-font-color0);
}

.xr-section-summary {
  grid-column: 1;
  color: var(--xr-font-color2);
  font-weight: 500;
  white-space: nowrap;
}

.xr-section-summary > em {
  font-weight: normal;
}

.xr-span-grid {
  grid-column-end: -1;
}

.xr-section-summary > span {
  display: inline-block;
  padding-left: 0.3em;
}

.xr-group-box-contents > input:checked + label > span {
  display: inline-block;
  padding-left: 0.6em;
}

.xr-section-summary-in:disabled + label {
  color: var(--xr-font-color2);
}

.xr-section-summary-in + label:before {
  display: inline-block;
  content: "►";
  font-size: 11px;
  width: 15px;
  text-align: center;
}

.xr-section-summary-in:disabled + label:before {
  color: var(--xr-disabled-color);
}

.xr-section-summary-in:checked + label:before {
  content: "▼";
}

.xr-section-summary-in:checked + label > span {
  display: none;
}

.xr-section-summary,
.xr-section-inline-details,
.xr-group-box-contents > label {
  padding-top: 4px;
}

.xr-section-inline-details {
  grid-column: 2 / -1;
}

.xr-section-details {
  grid-column: 1 / -1;
  margin-top: 4px;
  margin-bottom: 5px;
}

.xr-section-summary-in ~ .xr-section-details {
  display: none;
}

.xr-section-summary-in:checked ~ .xr-section-details {
  display: contents;
}

.xr-children {
  display: inline-grid;
  grid-template-columns: 100%;
  grid-column: 1 / -1;
  padding-top: 4px;
}

.xr-group-box {
  display: inline-grid;
  grid-template-columns: 0px 30px auto;
}

.xr-group-box-vline {
  grid-column-start: 1;
  border-right: 0.2em solid;
  border-color: var(--xr-border-color);
  width: 0px;
}

.xr-group-box-hline {
  grid-column-start: 2;
  grid-row-start: 1;
  height: 1em;
  width: 26px;
  border-bottom: 0.2em solid;
  border-color: var(--xr-border-color);
}

.xr-group-box-contents {
  grid-column-start: 3;
  padding-bottom: 4px;
}

.xr-group-box-contents > label::before {
  content: "📂";
  padding-right: 0.3em;
}

.xr-group-box-contents > input:checked + label::before {
  content: "📁";
}

.xr-group-box-contents > input:checked + label {
  padding-bottom: 0px;
}

.xr-group-box-contents > input:checked ~ .xr-sections {
  display: none;
}

.xr-group-box-contents > input + label > span {
  display: none;
}

.xr-group-box-ellipsis {
  font-size: 1.4em;
  font-weight: 900;
  color: var(--xr-font-color2);
  letter-spacing: 0.15em;
  cursor: default;
}

.xr-array-wrap {
  grid-column: 1 / -1;
  display: grid;
  grid-template-columns: 20px auto;
}

.xr-array-wrap > label {
  grid-column: 1;
  vertical-align: top;
}

.xr-preview {
  color: var(--xr-font-color3);
}

.xr-array-preview,
.xr-array-data {
  padding: 0 5px !important;
  grid-column: 2;
}

.xr-array-data,
.xr-array-in:checked ~ .xr-array-preview {
  display: none;
}

.xr-array-in:checked ~ .xr-array-data,
.xr-array-preview {
  display: inline-block;
}

.xr-dim-list {
  display: inline-block !important;
  list-style: none;
  padding: 0 !important;
  margin: 0;
}

.xr-dim-list li {
  display: inline-block;
  padding: 0;
  margin: 0;
}

.xr-dim-list:before {
  content: "(";
}

.xr-dim-list:after {
  content: ")";
}

.xr-dim-list li:not(:last-child):after {
  content: ",";
  padding-right: 5px;
}

.xr-has-index {
  font-weight: bold;
}

.xr-var-list,
.xr-var-item {
  display: contents;
}

.xr-var-item > div,
.xr-var-item label,
.xr-var-item > .xr-var-name span {
  background-color: var(--xr-background-color-row-even);
  border-color: var(--xr-background-color-row-odd);
  margin-bottom: 0;
  padding-top: 2px;
}

.xr-var-item > .xr-var-name:hover span {
  padding-right: 5px;
}

.xr-var-list > li:nth-child(odd) > div,
.xr-var-list > li:nth-child(odd) > label,
.xr-var-list > li:nth-child(odd) > .xr-var-name span {
  background-color: var(--xr-background-color-row-odd);
  border-color: var(--xr-background-color-row-even);
}

.xr-var-name {
  grid-column: 1;
}

.xr-var-dims {
  grid-column: 2;
}

.xr-var-dtype {
  grid-column: 3;
  text-align: right;
  color: var(--xr-font-color2);
}

.xr-var-preview {
  grid-column: 4;
}

.xr-index-preview {
  grid-column: 2 / 5;
  color: var(--xr-font-color2);
}

.xr-var-name,
.xr-var-dims,
.xr-var-dtype,
.xr-preview,
.xr-attrs dt {
  white-space: nowrap;
  overflow: hidden;
  text-overflow: ellipsis;
  padding-right: 10px;
}

.xr-var-name:hover,
.xr-var-dims:hover,
.xr-var-dtype:hover,
.xr-attrs dt:hover {
  overflow: visible;
  width: auto;
  z-index: 1;
}

.xr-var-attrs,
.xr-var-data,
.xr-index-data {
  display: none;
  border-top: 2px dotted var(--xr-background-color);
  padding-bottom: 20px !important;
  padding-top: 10px !important;
}

.xr-var-attrs-in + label,
.xr-var-data-in + label,
.xr-index-data-in + label {
  padding: 0 1px;
}

.xr-var-attrs-in:checked ~ .xr-var-attrs,
.xr-var-data-in:checked ~ .xr-var-data,
.xr-index-data-in:checked ~ .xr-index-data {
  display: block;
}

.xr-var-data > table {
  float: right;
}

.xr-var-data > pre,
.xr-index-data > pre,
.xr-var-data > table > tbody > tr {
  background-color: transparent !important;
}

.xr-var-name span,
.xr-var-data,
.xr-index-name div,
.xr-index-data,
.xr-attrs {
  padding-left: 25px !important;
}

.xr-attrs,
.xr-var-attrs,
.xr-var-data,
.xr-index-data {
  grid-column: 1 / -1;
}

dl.xr-attrs {
  padding: 0;
  margin: 0;
  display: grid;
  grid-template-columns: 125px auto;
}

.xr-attrs dt,
.xr-attrs dd {
  padding: 0;
  margin: 0;
  float: left;
  padding-right: 10px;
  width: auto;
}

.xr-attrs dt {
  font-weight: normal;
  grid-column: 1;
}

.xr-attrs dt:hover span {
  display: inline-block;
  background: var(--xr-background-color);
  padding-right: 10px;
}

.xr-attrs dd {
  grid-column: 2;
  white-space: pre-wrap;
  word-break: break-all;
}

.xr-icon-database,
.xr-icon-file-text2,
.xr-no-icon {
  display: inline-block;
  vertical-align: middle;
  width: 1em;
  height: 1.5em !important;
  stroke-width: 0;
  stroke: currentColor;
  fill: currentColor;
}

.xr-var-attrs-in:checked + label > .xr-icon-file-text2,
.xr-var-data-in:checked + label > .xr-icon-database,
.xr-index-data-in:checked + label > .xr-icon-database {
  color: var(--xr-font-color0);
  filter: drop-shadow(1px 1px 5px var(--xr-font-color2));
  stroke-width: 0.8px;
}
</style><pre class='xr-text-repr-fallback'>&lt;xarray.DataTree&gt;
Group: /
├── Group: /posterior
│       Dimensions:                  (chain: 4, draw: 1000)
│       Coordinates:
│         * chain                    (chain) int64 32B 0 1 2 3
│         * draw                     (draw) int64 8kB 0 1 2 3 4 ... 995 996 997 998 999
│       Data variables:
│           src.blackbodyrad_1.kT    (chain, draw) float64 32kB ...
│           src.blackbodyrad_1.norm  (chain, draw) float64 32kB ...
│           src.powerlaw_1.alpha     (chain, draw) float64 32kB ...
│           src.powerlaw_1.norm      (chain, draw) float64 32kB ...
│           src.tbabs_1.nh           (chain, draw) float64 32kB ...
│       Attributes:
│           created_at:                 2026-11-25T23:04:38.248174+00:00
│           creation_library:           ArviZ
│           creation_library_version:   1.3.0
│           creation_library_language:  Python
│           sample_dims:                [&#x27;chain&#x27;, &#x27;draw&#x27;]
├── Group: /prior
│       Dimensions:                  (chain: 1, draw: 4000)
│       Coordinates:
│         * chain                    (chain) int64 8B 0
│         * draw                     (draw) int64 32kB 0 1 2 3 4 ... 3996 3997 3998 3999
│       Data variables:
│           src.blackbodyrad_1.kT    (chain, draw) float64 32kB ...
│           src.blackbodyrad_1.norm  (chain, draw) float64 32kB ...
│           src.powerlaw_1.alpha     (chain, draw) float64 32kB ...
│           src.powerlaw_1.norm      (chain, draw) float64 32kB ...
│           src.tbabs_1.nh           (chain, draw) float64 32kB ...
│       Attributes:
│           created_at:                 2026-11-25T23:04:38.249482+00:00
│           creation_library:           ArviZ
│           creation_library_version:   1.3.0
│           creation_library_language:  Python
│           sample_dims:                [&#x27;chain&#x27;, &#x27;draw&#x27;]
├── Group: /posterior_predictive
│       Dimensions:            (chain: 4, draw: 1000, observed.PN_dim_0: 102)
│       Coordinates:
│         * chain              (chain) int64 32B 0 1 2 3
│         * draw               (draw) int64 8kB 0 1 2 3 4 5 ... 994 995 996 997 998 999
│         * observed.PN_dim_0  (observed.PN_dim_0) int64 816B 0 1 2 3 ... 98 99 100 101
│       Data variables:
│           observed.PN        (chain, draw, observed.PN_dim_0) int64 3MB ...
│       Attributes:
│           created_at:                 2026-11-25T23:04:38.251546+00:00
│           creation_library:           ArviZ
│           creation_library_version:   1.3.0
│           creation_library_language:  Python
│           sample_dims:                [&#x27;chain&#x27;, &#x27;draw&#x27;]
├── Group: /log_likelihood
│       Dimensions:            (chain: 4, draw: 1000, observed.PN_dim_0: 102)
│       Coordinates:
│         * chain              (chain) int64 32B 0 1 2 3
│         * draw               (draw) int64 8kB 0 1 2 3 4 5 ... 994 995 996 997 998 999
│         * observed.PN_dim_0  (observed.PN_dim_0) int64 816B 0 1 2 3 ... 98 99 100 101
│       Data variables:
│           observed.PN        (chain, draw, observed.PN_dim_0) float64 3MB ...
│       Attributes:
│           created_at:                 2026-11-25T23:04:38.252235+00:00
│           creation_library:           ArviZ
│           creation_library_version:   1.3.0
│           creation_library_language:  Python
│           sample_dims:                [&#x27;chain&#x27;, &#x27;draw&#x27;]
└── Group: /observed_data
        Dimensions:            (observed.PN_dim_0: 102)
        Coordinates:
          * observed.PN_dim_0  (observed.PN_dim_0) int64 816B 0 1 2 3 ... 98 99 100 101
        Data variables:
            observed.PN        (observed.PN_dim_0) int64 816B ...
        Attributes:
            created_at:                 2026-11-25T23:04:38.252661+00:00
            creation_library:           ArviZ
            creation_library_version:   1.3.0
            creation_library_language:  Python
            sample_dims:                []</pre><div class='xr-wrap' style='display:none'><div class='xr-header'><div class='xr-obj-type'>xarray.DataTree</div></div><ul class='xr-sections'><li class='xr-section-item'><div class='xr-children'><div class='xr-group-box'><div class='xr-group-box-vline' style='height: 100%'></div><div class='xr-group-box-hline'></div><div class='xr-group-box-contents'><input id='group-c95b65ea-2d0a-4ef3-8218-c188ba075c20' type='checkbox' checked /><label for='group-c95b65ea-2d0a-4ef3-8218-c188ba075c20' title='Expand/collapse group'>/posterior<span>(12)</span></label><ul class='xr-sections'><li class='xr-section-item'><input id='section-f79da4d9-4184-4580-98db-bff794a90d4d' class='xr-section-summary-in' type='checkbox' disabled /><label for='section-f79da4d9-4184-4580-98db-bff794a90d4d' class='xr-section-summary'>Dimensions:</label><div class='xr-section-inline-details'><ul class='xr-dim-list'><li><span class='xr-has-index'>chain</span>: 4</li><li><span class='xr-has-index'>draw</span>: 1000</li></ul></div></li><li class='xr-section-item'><input id='section-0c049045-cfd2-4caa-bf44-7a4860421e3e' class='xr-section-summary-in' type='checkbox' checked /><label for='section-0c049045-cfd2-4caa-bf44-7a4860421e3e' class='xr-section-summary' title='Expand/collapse section'>Coordinates: <span>(2)</span></label><div class='xr-section-inline-details'></div><div class='xr-section-details'><ul class='xr-var-list'><li class='xr-var-item'><div class='xr-var-name'><span class='xr-has-index'>chain</span></div><div class='xr-var-dims'>(chain)</div><div class='xr-var-dtype'>int64</div><div class='xr-var-preview xr-preview'>0 1 2 3</div><input id='attrs-e302335e-fd96-456c-9cb5-51606ec93c99' class='xr-var-attrs-in' type='checkbox' disabled><label for='attrs-e302335e-fd96-456c-9cb5-51606ec93c99' title='Show/Hide attributes'><svg class='icon xr-icon-file-text2'><use xlink:href='#icon-file-text2'></use></svg></label><input id='data-40c969b1-3eb4-46d5-b78f-52014ae37889' class='xr-var-data-in' type='checkbox'><label for='data-40c969b1-3eb4-46d5-b78f-52014ae37889' title='Show/Hide data repr'><svg class='icon xr-icon-database'><use xlink:href='#icon-database'></use></svg></label><div class='xr-var-attrs'><dl class='xr-attrs'></dl></div><div class='xr-var-data'><pre>array([0, 1, 2, 3])</pre></div></li><li class='xr-var-item'><div class='xr-var-name'><span class='xr-has-index'>draw</span></div><div class='xr-var-dims'>(draw)</div><div class='xr-var-dtype'>int64</div><div class='xr-var-preview xr-preview'>0 1 2 3 4 5 ... 995 996 997 998 999</div><input id='attrs-ded130e5-1989-45d3-91e1-9090a2c4ac5e' class='xr-var-attrs-in' type='checkbox' disabled><label for='attrs-ded130e5-1989-45d3-91e1-9090a2c4ac5e' title='Show/Hide attributes'><svg class='icon xr-icon-file-text2'><use xlink:href='#icon-file-text2'></use></svg></label><input id='data-a8c728ea-cd3b-47c9-a249-d2dfc79f9033' class='xr-var-data-in' type='checkbox'><label for='data-a8c728ea-cd3b-47c9-a249-d2dfc79f9033' title='Show/Hide data repr'><svg class='icon xr-icon-database'><use xlink:href='#icon-database'></use></svg></label><div class='xr-var-attrs'><dl class='xr-attrs'></dl></div><div class='xr-var-data'><pre>array([  0,   1,   2, ..., 997, 998, 999], shape=(1000,))</pre></div></li></ul></div></li><li class='xr-section-item'><input id='section-5d37978c-b146-4fa6-bab7-ea57871ba3fd' class='xr-section-summary-in' type='checkbox' checked /><label for='section-5d37978c-b146-4fa6-bab7-ea57871ba3fd' class='xr-section-summary' title='Expand/collapse section'>Data variables: <span>(5)</span></label><div class='xr-section-inline-details'></div><div class='xr-section-details'><ul class='xr-var-list'><li class='xr-var-item'><div class='xr-var-name'><span>src.blackbodyrad_1.kT</span></div><div class='xr-var-dims'>(chain, draw)</div><div class='xr-var-dtype'>float64</div><div class='xr-var-preview xr-preview'>...</div><input id='attrs-5bef8bec-0cf4-4183-a09f-066670f2203f' class='xr-var-attrs-in' type='checkbox' disabled><label for='attrs-5bef8bec-0cf4-4183-a09f-066670f2203f' title='Show/Hide attributes'><svg class='icon xr-icon-file-text2'><use xlink:href='#icon-file-text2'></use></svg></label><input id='data-e26db937-8540-4e80-8268-1e39567f7c9d' class='xr-var-data-in' type='checkbox'><label for='data-e26db937-8540-4e80-8268-1e39567f7c9d' title='Show/Hide data repr'><svg class='icon xr-icon-database'><use xlink:href='#icon-database'></use></svg></label><div class='xr-var-attrs'><dl class='xr-attrs'></dl></div><div class='xr-var-data'><pre>Array([[0.70265659, 0.72383391, 0.7231301 , ..., 0.73360141, 0.71502487,0.72865242],[0.74168956, 0.73986156, 0.74061954, ..., 0.73419139, 0.74329358,0.74364323],[0.70737433, 0.71436893, 0.72262681, ..., 0.73240554, 0.73359836,0.74377554],[0.75338455, 0.77667396, 0.74126273, ..., 0.71056016, 0.71065225,0.80572385]], dtype=float64)</pre></div></li><li class='xr-var-item'><div class='xr-var-name'><span>src.blackbodyrad_1.norm</span></div><div class='xr-var-dims'>(chain, draw)</div><div class='xr-var-dtype'>float64</div><div class='xr-var-preview xr-preview'>...</div><input id='attrs-be0fcc91-dbb9-4dec-ad69-f6b377ce7bec' class='xr-var-attrs-in' type='checkbox' disabled><label for='attrs-be0fcc91-dbb9-4dec-ad69-f6b377ce7bec' title='Show/Hide attributes'><svg class='icon xr-icon-file-text2'><use xlink:href='#icon-file-text2'></use></svg></label><input id='data-3029cc4f-8180-4746-8106-85dfbfc588fa' class='xr-var-data-in' type='checkbox'><label for='data-3029cc4f-8180-4746-8106-85dfbfc588fa' title='Show/Hide data repr'><svg class='icon xr-icon-database'><use xlink:href='#icon-database'></use></svg></label><div class='xr-var-attrs'><dl class='xr-attrs'></dl></div><div class='xr-var-data'><pre>Array([[0.22756428, 0.2227986 , 0.21807834, ..., 0.22492001, 0.22358074,0.22485467],[0.19914858, 0.20433818, 0.21543171, ..., 0.20519976, 0.19946928,0.23091663],[0.20101262, 0.19735721, 0.2225197 , ..., 0.1933553 , 0.19492895,0.19120407],[0.17359516, 0.17366673, 0.18799699, ..., 0.26158284, 0.24173598,0.1394153 ]], dtype=float64)</pre></div></li><li class='xr-var-item'><div class='xr-var-name'><span>src.powerlaw_1.alpha</span></div><div class='xr-var-dims'>(chain, draw)</div><div class='xr-var-dtype'>float64</div><div class='xr-var-preview xr-preview'>...</div><input id='attrs-94263a17-cedd-4285-b106-fa0f3b1e7b86' class='xr-var-attrs-in' type='checkbox' disabled><label for='attrs-94263a17-cedd-4285-b106-fa0f3b1e7b86' title='Show/Hide attributes'><svg class='icon xr-icon-file-text2'><use xlink:href='#icon-file-text2'></use></svg></label><input id='data-f11628ba-b5bb-4f32-b14a-8437063fbdaa' class='xr-var-data-in' type='checkbox'><label for='data-f11628ba-b5bb-4f32-b14a-8437063fbdaa' title='Show/Hide data repr'><svg class='icon xr-icon-database'><use xlink:href='#icon-database'></use></svg></label><div class='xr-var-attrs'><dl class='xr-attrs'></dl></div><div class='xr-var-data'><pre>Array([[1.96301792, 1.96414872, 1.96411479, ..., 1.99943262, 1.89123932,2.02509701],[2.0633612 , 2.05881328, 2.06764238, ..., 2.04808857, 2.03141571,2.03777146],[1.94957887, 1.96015647, 2.08070425, ..., 2.06067743, 2.05061273,2.05231371],[2.04561738, 2.11305195, 2.04910981, ..., 1.91785496, 1.89113907,2.10195043]], dtype=float64)</pre></div></li><li class='xr-var-item'><div class='xr-var-name'><span>src.powerlaw_1.norm</span></div><div class='xr-var-dims'>(chain, draw)</div><div class='xr-var-dtype'>float64</div><div class='xr-var-preview xr-preview'>...</div><input id='attrs-06099165-7688-45ad-91bc-1cd546e0ee94' class='xr-var-attrs-in' type='checkbox' disabled><label for='attrs-06099165-7688-45ad-91bc-1cd546e0ee94' title='Show/Hide attributes'><svg class='icon xr-icon-file-text2'><use xlink:href='#icon-file-text2'></use></svg></label><input id='data-0553d8ae-4464-4a11-9cbe-89c9df1cd365' class='xr-var-data-in' type='checkbox'><label for='data-0553d8ae-4464-4a11-9cbe-89c9df1cd365' title='Show/Hide data repr'><svg class='icon xr-icon-database'><use xlink:href='#icon-database'></use></svg></label><div class='xr-var-attrs'><dl class='xr-attrs'></dl></div><div class='xr-var-data'><pre>Array([[0.00025405, 0.00025303, 0.00025073, ..., 0.00023595, 0.00023039,0.00024496],[0.00025067, 0.00025167, 0.00025952, ..., 0.00026321, 0.00026015,0.00023534],[0.00026985, 0.00027467, 0.00027068, ..., 0.00028426, 0.00027892,0.00027118],[0.00028346, 0.00027445, 0.00027759, ..., 0.00021434, 0.00021665,0.00029344]], dtype=float64)</pre></div></li><li class='xr-var-item'><div class='xr-var-name'><span>src.tbabs_1.nh</span></div><div class='xr-var-dims'>(chain, draw)</div><div class='xr-var-dtype'>float64</div><div class='xr-var-preview xr-preview'>...</div><input id='attrs-9b216205-b186-41cd-b7e5-37d2edacc144' class='xr-var-attrs-in' type='checkbox' disabled><label for='attrs-9b216205-b186-41cd-b7e5-37d2edacc144' title='Show/Hide attributes'><svg class='icon xr-icon-file-text2'><use xlink:href='#icon-file-text2'></use></svg></label><input id='data-4cccf7a3-ea77-4c39-82fb-0d735b3bba47' class='xr-var-data-in' type='checkbox'><label for='data-4cccf7a3-ea77-4c39-82fb-0d735b3bba47' title='Show/Hide data repr'><svg class='icon xr-icon-database'><use xlink:href='#icon-database'></use></svg></label><div class='xr-var-attrs'><dl class='xr-attrs'></dl></div><div class='xr-var-data'><pre>Array([[0.08596877, 0.08733981, 0.08811486, ..., 0.07224061, 0.05619047,0.08266987],[0.08137155, 0.08709199, 0.08671675, ..., 0.09705027, 0.08609495,0.08063037],[0.09926953, 0.10330469, 0.11694349, ..., 0.10455245, 0.11115331,0.10457763],[0.11328081, 0.11465615, 0.10385556, ..., 0.05523466, 0.04770369,0.12017637]], dtype=float64)</pre></div></li></ul></div></li><li class='xr-section-item'><input id='section-39319699-9996-45e6-a235-8aba54210df6' class='xr-section-summary-in' type='checkbox' checked /><label for='section-39319699-9996-45e6-a235-8aba54210df6' class='xr-section-summary' title='Expand/collapse section'>Attributes: <span>(5)</span></label><div class='xr-section-inline-details'></div><div class='xr-section-details'><dl class='xr-attrs'><dt><span>created_at :</span></dt><dd>2026-11-25T23:04:38.248174+00:00</dd><dt><span>creation_library :</span></dt><dd>ArviZ</dd><dt><span>creation_library_version :</span></dt><dd>1.3.0</dd><dt><span>creation_library_language :</span></dt><dd>Python</dd><dt><span>sample_dims :</span></dt><dd>[&#x27;chain&#x27;, &#x27;draw&#x27;]</dd></dl></div></li></ul></div></div><div class='xr-group-box'><div class='xr-group-box-vline' style='height: 100%'></div><div class='xr-group-box-hline'></div><div class='xr-group-box-contents'><input id='group-25de7b24-f535-4629-99ea-e2be1d33372d' type='checkbox' checked /><label for='group-25de7b24-f535-4629-99ea-e2be1d33372d' title='Expand/collapse group'>/prior<span>(12)</span></label><ul class='xr-sections'><li class='xr-section-item'><input id='section-b1b03be8-5be3-46bb-8e75-ce6fc6dd887a' class='xr-section-summary-in' type='checkbox' disabled /><label for='section-b1b03be8-5be3-46bb-8e75-ce6fc6dd887a' class='xr-section-summary'>Dimensions:</label><div class='xr-section-inline-details'><ul class='xr-dim-list'><li><span class='xr-has-index'>chain</span>: 1</li><li><span class='xr-has-index'>draw</span>: 4000</li></ul></div></li><li class='xr-section-item'><input id='section-f11d7798-d22f-4b13-88fc-4fda953fbfcf' class='xr-section-summary-in' type='checkbox' checked /><label for='section-f11d7798-d22f-4b13-88fc-4fda953fbfcf' class='xr-section-summary' title='Expand/collapse section'>Coordinates: <span>(2)</span></label><div class='xr-section-inline-details'></div><div class='xr-section-details'><ul class='xr-var-list'><li class='xr-var-item'><div class='xr-var-name'><span class='xr-has-index'>chain</span></div><div class='xr-var-dims'>(chain)</div><div class='xr-var-dtype'>int64</div><div class='xr-var-preview xr-preview'>0</div><input id='attrs-ccbb9229-d295-4bbd-aeb2-eed81ddf39b3' class='xr-var-attrs-in' type='checkbox' disabled><label for='attrs-ccbb9229-d295-4bbd-aeb2-eed81ddf39b3' title='Show/Hide attributes'><svg class='icon xr-icon-file-text2'><use xlink:href='#icon-file-text2'></use></svg></label><input id='data-d9c259c6-e3e5-4232-aecc-875c608a5dcf' class='xr-var-data-in' type='checkbox'><label for='data-d9c259c6-e3e5-4232-aecc-875c608a5dcf' title='Show/Hide data repr'><svg class='icon xr-icon-database'><use xlink:href='#icon-database'></use></svg></label><div class='xr-var-attrs'><dl class='xr-attrs'></dl></div><div class='xr-var-data'><pre>array([0])</pre></div></li><li class='xr-var-item'><div class='xr-var-name'><span class='xr-has-index'>draw</span></div><div class='xr-var-dims'>(draw)</div><div class='xr-var-dtype'>int64</div><div class='xr-var-preview xr-preview'>0 1 2 3 4 ... 3996 3997 3998 3999</div><input id='attrs-53ab7de4-5e0e-4552-8bd5-bb89a532c510' class='xr-var-attrs-in' type='checkbox' disabled><label for='attrs-53ab7de4-5e0e-4552-8bd5-bb89a532c510' title='Show/Hide attributes'><svg class='icon xr-icon-file-text2'><use xlink:href='#icon-file-text2'></use></svg></label><input id='data-03c5f801-0b37-417f-9582-b81fc2e1daa8' class='xr-var-data-in' type='checkbox'><label for='data-03c5f801-0b37-417f-9582-b81fc2e1daa8' title='Show/Hide data repr'><svg class='icon xr-icon-database'><use xlink:href='#icon-database'></use></svg></label><div class='xr-var-attrs'><dl class='xr-attrs'></dl></div><div class='xr-var-data'><pre>array([   0,    1,    2, ..., 3997, 3998, 3999], shape=(4000,))</pre></div></li></ul></div></li><li class='xr-section-item'><input id='section-1adbd3f0-0031-4b2e-a181-88c6c90b9376' class='xr-section-summary-in' type='checkbox' checked /><label for='section-1adbd3f0-0031-4b2e-a181-88c6c90b9376' class='xr-section-summary' title='Expand/collapse section'>Data variables: <span>(5)</span></label><div class='xr-section-inline-details'></div><div class='xr-section-details'><ul class='xr-var-list'><li class='xr-var-item'><div class='xr-var-name'><span>src.blackbodyrad_1.kT</span></div><div class='xr-var-dims'>(chain, draw)</div><div class='xr-var-dtype'>float64</div><div class='xr-var-preview xr-preview'>...</div><input id='attrs-c61ef98a-1087-4304-80ce-1d8e21028b9f' class='xr-var-attrs-in' type='checkbox' disabled><label for='attrs-c61ef98a-1087-4304-80ce-1d8e21028b9f' title='Show/Hide attributes'><svg class='icon xr-icon-file-text2'><use xlink:href='#icon-file-text2'></use></svg></label><input id='data-553f5d44-9359-4c67-bb75-4d090d839746' class='xr-var-data-in' type='checkbox'><label for='data-553f5d44-9359-4c67-bb75-4d090d839746' title='Show/Hide data repr'><svg class='icon xr-icon-database'><use xlink:href='#icon-database'></use></svg></label><div class='xr-var-attrs'><dl class='xr-attrs'></dl></div><div class='xr-var-data'><pre>Array([[1.82792738, 0.61227502, 1.96706314, ..., 1.68287858, 1.5414252 ,0.33405189]], dtype=float64)</pre></div></li><li class='xr-var-item'><div class='xr-var-name'><span>src.blackbodyrad_1.norm</span></div><div class='xr-var-dims'>(chain, draw)</div><div class='xr-var-dtype'>float64</div><div class='xr-var-preview xr-preview'>...</div><input id='attrs-e6dc44c7-2b2e-4017-a0b3-55ac842fc146' class='xr-var-attrs-in' type='checkbox' disabled><label for='attrs-e6dc44c7-2b2e-4017-a0b3-55ac842fc146' title='Show/Hide attributes'><svg class='icon xr-icon-file-text2'><use xlink:href='#icon-file-text2'></use></svg></label><input id='data-2e6e6ef4-6fe3-4778-ab53-efbff36696a2' class='xr-var-data-in' type='checkbox'><label for='data-2e6e6ef4-6fe3-4778-ab53-efbff36696a2' title='Show/Hide data repr'><svg class='icon xr-icon-database'><use xlink:href='#icon-database'></use></svg></label><div class='xr-var-attrs'><dl class='xr-attrs'></dl></div><div class='xr-var-data'><pre>Array([[0.03843465, 0.22928901, 0.05862891, ..., 0.38482935, 0.81615488,0.03124089]], dtype=float64)</pre></div></li><li class='xr-var-item'><div class='xr-var-name'><span>src.powerlaw_1.alpha</span></div><div class='xr-var-dims'>(chain, draw)</div><div class='xr-var-dtype'>float64</div><div class='xr-var-preview xr-preview'>...</div><input id='attrs-efb82aa3-fc86-416c-a85e-dcf8ac07f42e' class='xr-var-attrs-in' type='checkbox' disabled><label for='attrs-efb82aa3-fc86-416c-a85e-dcf8ac07f42e' title='Show/Hide attributes'><svg class='icon xr-icon-file-text2'><use xlink:href='#icon-file-text2'></use></svg></label><input id='data-418528c6-a133-4f23-8489-524407c9cc5f' class='xr-var-data-in' type='checkbox'><label for='data-418528c6-a133-4f23-8489-524407c9cc5f' title='Show/Hide data repr'><svg class='icon xr-icon-database'><use xlink:href='#icon-database'></use></svg></label><div class='xr-var-attrs'><dl class='xr-attrs'></dl></div><div class='xr-var-data'><pre>Array([[2.51357452, 2.12428015, 2.66330985, ..., 1.12520299, 1.57401973,2.90590233]], dtype=float64)</pre></div></li><li class='xr-var-item'><div class='xr-var-name'><span>src.powerlaw_1.norm</span></div><div class='xr-var-dims'>(chain, draw)</div><div class='xr-var-dtype'>float64</div><div class='xr-var-preview xr-preview'>...</div><input id='attrs-64054b22-69ae-4bde-865c-fbbcd8c8688b' class='xr-var-attrs-in' type='checkbox' disabled><label for='attrs-64054b22-69ae-4bde-865c-fbbcd8c8688b' title='Show/Hide attributes'><svg class='icon xr-icon-file-text2'><use xlink:href='#icon-file-text2'></use></svg></label><input id='data-085f31dd-67ea-4f39-893a-95030d467313' class='xr-var-data-in' type='checkbox'><label for='data-085f31dd-67ea-4f39-893a-95030d467313' title='Show/Hide data repr'><svg class='icon xr-icon-database'><use xlink:href='#icon-database'></use></svg></label><div class='xr-var-attrs'><dl class='xr-attrs'></dl></div><div class='xr-var-data'><pre>Array([[0.00015744, 0.00083621, 0.00029475, ..., 0.00021001, 0.00036539,0.00054366]], dtype=float64)</pre></div></li><li class='xr-var-item'><div class='xr-var-name'><span>src.tbabs_1.nh</span></div><div class='xr-var-dims'>(chain, draw)</div><div class='xr-var-dtype'>float64</div><div class='xr-var-preview xr-preview'>...</div><input id='attrs-1c74db74-0d5b-4b2d-a18b-335216bdee06' class='xr-var-attrs-in' type='checkbox' disabled><label for='attrs-1c74db74-0d5b-4b2d-a18b-335216bdee06' title='Show/Hide attributes'><svg class='icon xr-icon-file-text2'><use xlink:href='#icon-file-text2'></use></svg></label><input id='data-5f73f738-cd0b-4b52-a9cd-efb43643afd4' class='xr-var-data-in' type='checkbox'><label for='data-5f73f738-cd0b-4b52-a9cd-efb43643afd4' title='Show/Hide data repr'><svg class='icon xr-icon-database'><use xlink:href='#icon-database'></use></svg></label><div class='xr-var-attrs'><dl class='xr-attrs'></dl></div><div class='xr-var-data'><pre>Array([[0.89568125, 0.92789858, 0.57394575, ..., 0.81074073, 0.39609457,0.53546667]], dtype=float64)</pre></div></li></ul></div></li><li class='xr-section-item'><input id='section-0b15dd52-1804-43d8-8cdc-8ba74b374b3b' class='xr-section-summary-in' type='checkbox' checked /><label for='section-0b15dd52-1804-43d8-8cdc-8ba74b374b3b' class='xr-section-summary' title='Expand/collapse section'>Attributes: <span>(5)</span></label><div class='xr-section-inline-details'></div><div class='xr-section-details'><dl class='xr-attrs'><dt><span>created_at :</span></dt><dd>2026-11-25T23:04:38.249482+00:00</dd><dt><span>creation_library :</span></dt><dd>ArviZ</dd><dt><span>creation_library_version :</span></dt><dd>1.3.0</dd><dt><span>creation_library_language :</span></dt><dd>Python</dd><dt><span>sample_dims :</span></dt><dd>[&#x27;chain&#x27;, &#x27;draw&#x27;]</dd></dl></div></li></ul></div></div><div class='xr-group-box'><div class='xr-group-box-vline' style='height: 100%'></div><div class='xr-group-box-hline'></div><div class='xr-group-box-contents'><input id='group-be5181a9-47ad-4f32-a5ab-c3609fbd21d3' type='checkbox' checked /><label for='group-be5181a9-47ad-4f32-a5ab-c3609fbd21d3' title='Expand/collapse group'>/posterior_predictive<span>(9)</span></label><ul class='xr-sections'><li class='xr-section-item'><input id='section-ce4f04ca-716e-46b9-ad58-0a0033b5a3b8' class='xr-section-summary-in' type='checkbox' disabled /><label for='section-ce4f04ca-716e-46b9-ad58-0a0033b5a3b8' class='xr-section-summary'>Dimensions:</label><div class='xr-section-inline-details'><ul class='xr-dim-list'><li><span class='xr-has-index'>chain</span>: 4</li><li><span class='xr-has-index'>draw</span>: 1000</li><li><span class='xr-has-index'>observed.PN_dim_0</span>: 102</li></ul></div></li><li class='xr-section-item'><input id='section-a7b71c51-0346-488d-9411-8f8b59fc9ce3' class='xr-section-summary-in' type='checkbox' checked /><label for='section-a7b71c51-0346-488d-9411-8f8b59fc9ce3' class='xr-section-summary' title='Expand/collapse section'>Coordinates: <span>(3)</span></label><div class='xr-section-inline-details'></div><div class='xr-section-details'><ul class='xr-var-list'><li class='xr-var-item'><div class='xr-var-name'><span class='xr-has-index'>chain</span></div><div class='xr-var-dims'>(chain)</div><div class='xr-var-dtype'>int64</div><div class='xr-var-preview xr-preview'>0 1 2 3</div><input id='attrs-7183bc4d-3f6f-4add-8968-347a8015282d' class='xr-var-attrs-in' type='checkbox' disabled><label for='attrs-7183bc4d-3f6f-4add-8968-347a8015282d' title='Show/Hide attributes'><svg class='icon xr-icon-file-text2'><use xlink:href='#icon-file-text2'></use></svg></label><input id='data-e566b84e-9509-43e1-98c6-fe598afeb57e' class='xr-var-data-in' type='checkbox'><label for='data-e566b84e-9509-43e1-98c6-fe598afeb57e' title='Show/Hide data repr'><svg class='icon xr-icon-database'><use xlink:href='#icon-database'></use></svg></label><div class='xr-var-attrs'><dl class='xr-attrs'></dl></div><div class='xr-var-data'><pre>array([0, 1, 2, 3])</pre></div></li><li class='xr-var-item'><div class='xr-var-name'><span class='xr-has-index'>draw</span></div><div class='xr-var-dims'>(draw)</div><div class='xr-var-dtype'>int64</div><div class='xr-var-preview xr-preview'>0 1 2 3 4 5 ... 995 996 997 998 999</div><input id='attrs-7f138de7-e466-468a-96ce-a4be822c9e45' class='xr-var-attrs-in' type='checkbox' disabled><label for='attrs-7f138de7-e466-468a-96ce-a4be822c9e45' title='Show/Hide attributes'><svg class='icon xr-icon-file-text2'><use xlink:href='#icon-file-text2'></use></svg></label><input id='data-782b5387-07e4-4794-81c4-c996646bf051' class='xr-var-data-in' type='checkbox'><label for='data-782b5387-07e4-4794-81c4-c996646bf051' title='Show/Hide data repr'><svg class='icon xr-icon-database'><use xlink:href='#icon-database'></use></svg></label><div class='xr-var-attrs'><dl class='xr-attrs'></dl></div><div class='xr-var-data'><pre>array([  0,   1,   2, ..., 997, 998, 999], shape=(1000,))</pre></div></li><li class='xr-var-item'><div class='xr-var-name'><span class='xr-has-index'>observed.PN_dim_0</span></div><div class='xr-var-dims'>(observed.PN_dim_0)</div><div class='xr-var-dtype'>int64</div><div class='xr-var-preview xr-preview'>0 1 2 3 4 5 ... 96 97 98 99 100 101</div><input id='attrs-5575899c-684f-4d11-bef9-5713f168015e' class='xr-var-attrs-in' type='checkbox' disabled><label for='attrs-5575899c-684f-4d11-bef9-5713f168015e' title='Show/Hide attributes'><svg class='icon xr-icon-file-text2'><use xlink:href='#icon-file-text2'></use></svg></label><input id='data-c3bf86ac-8e0e-40c0-901d-360110a0c422' class='xr-var-data-in' type='checkbox'><label for='data-c3bf86ac-8e0e-40c0-901d-360110a0c422' title='Show/Hide data repr'><svg class='icon xr-icon-database'><use xlink:href='#icon-database'></use></svg></label><div class='xr-var-attrs'><dl class='xr-attrs'></dl></div><div class='xr-var-data'><pre>array([  0,   1,   2,   3,   4,   5,   6,   7,   8,   9,  10,  11,  12,  13,14,  15,  16,  17,  18,  19,  20,  21,  22,  23,  24,  25,  26,  27,28,  29,  30,  31,  32,  33,  34,  35,  36,  37,  38,  39,  40,  41,42,  43,  44,  45,  46,  47,  48,  49,  50,  51,  52,  53,  54,  55,56,  57,  58,  59,  60,  61,  62,  63,  64,  65,  66,  67,  68,  69,70,  71,  72,  73,  74,  75,  76,  77,  78,  79,  80,  81,  82,  83,84,  85,  86,  87,  88,  89,  90,  91,  92,  93,  94,  95,  96,  97,98,  99, 100, 101])</pre></div></li></ul></div></li><li class='xr-section-item'><input id='section-4c10c75f-3a43-4147-9ff3-b57424d5850c' class='xr-section-summary-in' type='checkbox' checked /><label for='section-4c10c75f-3a43-4147-9ff3-b57424d5850c' class='xr-section-summary' title='Expand/collapse section'>Data variables: <span>(1)</span></label><div class='xr-section-inline-details'></div><div class='xr-section-details'><ul class='xr-var-list'><li class='xr-var-item'><div class='xr-var-name'><span>observed.PN</span></div><div class='xr-var-dims'>(chain, draw, observed.PN_dim_0)</div><div class='xr-var-dtype'>int64</div><div class='xr-var-preview xr-preview'>...</div><input id='attrs-e5e670be-31a0-4643-8a1c-08672ed10dc9' class='xr-var-attrs-in' type='checkbox' disabled><label for='attrs-e5e670be-31a0-4643-8a1c-08672ed10dc9' title='Show/Hide attributes'><svg class='icon xr-icon-file-text2'><use xlink:href='#icon-file-text2'></use></svg></label><input id='data-c7cdfcec-8299-48db-961d-d79d22a4c7b7' class='xr-var-data-in' type='checkbox'><label for='data-c7cdfcec-8299-48db-961d-d79d22a4c7b7' title='Show/Hide data repr'><svg class='icon xr-icon-database'><use xlink:href='#icon-database'></use></svg></label><div class='xr-var-attrs'><dl class='xr-attrs'></dl></div><div class='xr-var-data'><pre>Array([[[250, 248, 249, ...,  16,  21,  20],[203, 211, 213, ...,  15,  19,  18],[221, 212, 222, ...,  14,  24,  31],...,[204, 235, 266, ...,  20,  21,  25],[228, 213, 219, ...,  11,  15,  26],[204, 214, 222, ...,  17,  27,  23]],[[219, 204, 240, ...,   7,  26,  14],[210, 202, 219, ...,  12,  14,  15],[235, 256, 249, ...,  13,  25,  15],...,[221, 231, 232, ...,  20,  15,  30],[240, 235, 248, ...,  15,  10,  24],[221, 227, 224, ...,  15,  11,  22]],[[205, 204, 177, ...,  16,  22,  21],[222, 191, 211, ...,  27,  21,  17],[223, 191, 234, ...,  15,  18,  18],...,[226, 253, 238, ...,  21,  16,  23],[219, 201, 230, ...,  14,  20,  27],[223, 227, 249, ...,  16,  16,  20]],[[205, 257, 223, ...,  14,  16,  16],[226, 196, 202, ...,  15,  20,  19],[215, 226, 246, ...,  15,  22,  19],...,[211, 259, 204, ...,  11,  30,  34],[203, 201, 189, ...,  25,  21,  26],[233, 213, 228, ...,  10,  17,  31]]], dtype=int64)</pre></div></li></ul></div></li><li class='xr-section-item'><input id='section-241758a9-c623-4d47-9c04-31db31723bde' class='xr-section-summary-in' type='checkbox' checked /><label for='section-241758a9-c623-4d47-9c04-31db31723bde' class='xr-section-summary' title='Expand/collapse section'>Attributes: <span>(5)</span></label><div class='xr-section-inline-details'></div><div class='xr-section-details'><dl class='xr-attrs'><dt><span>created_at :</span></dt><dd>2026-11-25T23:04:38.251546+00:00</dd><dt><span>creation_library :</span></dt><dd>ArviZ</dd><dt><span>creation_library_version :</span></dt><dd>1.3.0</dd><dt><span>creation_library_language :</span></dt><dd>Python</dd><dt><span>sample_dims :</span></dt><dd>[&#x27;chain&#x27;, &#x27;draw&#x27;]</dd></dl></div></li></ul></div></div><div class='xr-group-box'><div class='xr-group-box-vline' style='height: 100%'></div><div class='xr-group-box-hline'></div><div class='xr-group-box-contents'><input id='group-7cfe5cb8-a30d-411d-9da2-3a49ce85eac1' type='checkbox' checked /><label for='group-7cfe5cb8-a30d-411d-9da2-3a49ce85eac1' title='Expand/collapse group'>/log_likelihood<span>(9)</span></label><ul class='xr-sections'><li class='xr-section-item'><input id='section-39f84e0e-3f40-41f3-8f76-88d8318d7f4d' class='xr-section-summary-in' type='checkbox' disabled /><label for='section-39f84e0e-3f40-41f3-8f76-88d8318d7f4d' class='xr-section-summary'>Dimensions:</label><div class='xr-section-inline-details'><ul class='xr-dim-list'><li><span class='xr-has-index'>chain</span>: 4</li><li><span class='xr-has-index'>draw</span>: 1000</li><li><span class='xr-has-index'>observed.PN_dim_0</span>: 102</li></ul></div></li><li class='xr-section-item'><input id='section-b6ec3c86-d28f-40d5-9776-5f0d2a4facf6' class='xr-section-summary-in' type='checkbox' checked /><label for='section-b6ec3c86-d28f-40d5-9776-5f0d2a4facf6' class='xr-section-summary' title='Expand/collapse section'>Coordinates: <span>(3)</span></label><div class='xr-section-inline-details'></div><div class='xr-section-details'><ul class='xr-var-list'><li class='xr-var-item'><div class='xr-var-name'><span class='xr-has-index'>chain</span></div><div class='xr-var-dims'>(chain)</div><div class='xr-var-dtype'>int64</div><div class='xr-var-preview xr-preview'>0 1 2 3</div><input id='attrs-1890bd6a-ed30-49d5-9ecf-01cdb84ac195' class='xr-var-attrs-in' type='checkbox' disabled><label for='attrs-1890bd6a-ed30-49d5-9ecf-01cdb84ac195' title='Show/Hide attributes'><svg class='icon xr-icon-file-text2'><use xlink:href='#icon-file-text2'></use></svg></label><input id='data-60eef097-519d-47fa-9c55-d4184c57160c' class='xr-var-data-in' type='checkbox'><label for='data-60eef097-519d-47fa-9c55-d4184c57160c' title='Show/Hide data repr'><svg class='icon xr-icon-database'><use xlink:href='#icon-database'></use></svg></label><div class='xr-var-attrs'><dl class='xr-attrs'></dl></div><div class='xr-var-data'><pre>array([0, 1, 2, 3])</pre></div></li><li class='xr-var-item'><div class='xr-var-name'><span class='xr-has-index'>draw</span></div><div class='xr-var-dims'>(draw)</div><div class='xr-var-dtype'>int64</div><div class='xr-var-preview xr-preview'>0 1 2 3 4 5 ... 995 996 997 998 999</div><input id='attrs-bddc7a34-4976-47c5-869b-b2bbc664c0b7' class='xr-var-attrs-in' type='checkbox' disabled><label for='attrs-bddc7a34-4976-47c5-869b-b2bbc664c0b7' title='Show/Hide attributes'><svg class='icon xr-icon-file-text2'><use xlink:href='#icon-file-text2'></use></svg></label><input id='data-6a1b1b9c-8291-4e53-adc7-da965ac83075' class='xr-var-data-in' type='checkbox'><label for='data-6a1b1b9c-8291-4e53-adc7-da965ac83075' title='Show/Hide data repr'><svg class='icon xr-icon-database'><use xlink:href='#icon-database'></use></svg></label><div class='xr-var-attrs'><dl class='xr-attrs'></dl></div><div class='xr-var-data'><pre>array([  0,   1,   2, ..., 997, 998, 999], shape=(1000,))</pre></div></li><li class='xr-var-item'><div class='xr-var-name'><span class='xr-has-index'>observed.PN_dim_0</span></div><div class='xr-var-dims'>(observed.PN_dim_0)</div><div class='xr-var-dtype'>int64</div><div class='xr-var-preview xr-preview'>0 1 2 3 4 5 ... 96 97 98 99 100 101</div><input id='attrs-e6dc8fba-0515-430c-b725-eafe5b98f4c7' class='xr-var-attrs-in' type='checkbox' disabled><label for='attrs-e6dc8fba-0515-430c-b725-eafe5b98f4c7' title='Show/Hide attributes'><svg class='icon xr-icon-file-text2'><use xlink:href='#icon-file-text2'></use></svg></label><input id='data-1f102d7b-e2e9-4f76-95db-479354c18a78' class='xr-var-data-in' type='checkbox'><label for='data-1f102d7b-e2e9-4f76-95db-479354c18a78' title='Show/Hide data repr'><svg class='icon xr-icon-database'><use xlink:href='#icon-database'></use></svg></label><div class='xr-var-attrs'><dl class='xr-attrs'></dl></div><div class='xr-var-data'><pre>array([  0,   1,   2,   3,   4,   5,   6,   7,   8,   9,  10,  11,  12,  13,14,  15,  16,  17,  18,  19,  20,  21,  22,  23,  24,  25,  26,  27,28,  29,  30,  31,  32,  33,  34,  35,  36,  37,  38,  39,  40,  41,42,  43,  44,  45,  46,  47,  48,  49,  50,  51,  52,  53,  54,  55,56,  57,  58,  59,  60,  61,  62,  63,  64,  65,  66,  67,  68,  69,70,  71,  72,  73,  74,  75,  76,  77,  78,  79,  80,  81,  82,  83,84,  85,  86,  87,  88,  89,  90,  91,  92,  93,  94,  95,  96,  97,98,  99, 100, 101])</pre></div></li></ul></div></li><li class='xr-section-item'><input id='section-e69f0174-609f-4c73-bbd0-76ac4b40354b' class='xr-section-summary-in' type='checkbox' checked /><label for='section-e69f0174-609f-4c73-bbd0-76ac4b40354b' class='xr-section-summary' title='Expand/collapse section'>Data variables: <span>(1)</span></label><div class='xr-section-inline-details'></div><div class='xr-section-details'><ul class='xr-var-list'><li class='xr-var-item'><div class='xr-var-name'><span>observed.PN</span></div><div class='xr-var-dims'>(chain, draw, observed.PN_dim_0)</div><div class='xr-var-dtype'>float64</div><div class='xr-var-preview xr-preview'>...</div><input id='attrs-ecd39ecd-88ab-4002-8083-1f4ac66920ee' class='xr-var-attrs-in' type='checkbox' disabled><label for='attrs-ecd39ecd-88ab-4002-8083-1f4ac66920ee' title='Show/Hide attributes'><svg class='icon xr-icon-file-text2'><use xlink:href='#icon-file-text2'></use></svg></label><input id='data-0ab27955-f400-4e52-85be-d988b3ea9ea6' class='xr-var-data-in' type='checkbox'><label for='data-0ab27955-f400-4e52-85be-d988b3ea9ea6' title='Show/Hide data repr'><svg class='icon xr-icon-database'><use xlink:href='#icon-database'></use></svg></label><div class='xr-var-attrs'><dl class='xr-attrs'></dl></div><div class='xr-var-data'><pre>Array([[[ -7.54524693,  -3.74035686,  -5.65283684, ...,  -2.93085382,-2.42402411,  -2.65101097],[ -7.92894318,  -3.80349839,  -5.44567501, ...,  -2.84111769,-2.43393944,  -2.69501924],[ -8.61009809,  -3.95404612,  -5.06036763, ...,  -2.88664368,-2.42705168,  -2.65876874],...,[ -6.20474838,  -3.63231932,  -6.34062384, ...,  -3.31027338,-2.47179675,  -2.44130519],[ -5.80903824,  -3.64210387,  -6.64070449, ...,  -2.73297452,-2.47273898,  -2.86281468],[ -6.70176923,  -3.65388429,  -6.06502374, ...,  -3.42130341,-2.50331145,  -2.42719917]],[[ -5.3480045 ,  -3.692675  ,  -7.29363348, ...,  -3.63881505,-2.58636646,  -2.42429326],[ -6.30243011,  -3.6339006 ,  -6.38287889, ...,  -3.57058108,-2.5594325 ,  -2.42138978],[ -5.09319434,  -3.76865042,  -7.90784322, ...,  -3.44531353,-2.51794818,  -2.42232599],...[ -5.99278113,  -3.64153067,  -7.17023414, ...,  -3.12856836,-2.43229021,  -2.49781607],[ -8.39201279,  -3.88313855,  -5.38534204, ...,  -3.11241876,-2.43024114,  -2.50367536],[ -7.8335079 ,  -3.7879273 ,  -5.58350919, ...,  -3.17427055,-2.44148249,  -2.47305133]],[[ -8.60046285,  -3.92766371,  -5.29146435, ...,  -2.93331769,-2.4216347 ,  -2.58858917],[ -8.60446294,  -3.95994932,  -5.16260907, ...,  -3.37447494,-2.50489769,  -2.42213864],[ -6.88936031,  -3.6573013 ,  -6.27812486, ...,  -3.08228926,-2.4272142 ,  -2.51200255],...,[ -6.91661467,  -3.6814094 ,  -5.64257126, ...,  -3.14219644,-2.43193181,  -2.5086609 ],[ -5.80066934,  -3.63905423,  -6.47076879, ...,  -2.93165218,-2.42377023,  -2.64737727],[ -7.85991606,  -3.78632703,  -5.69607004, ...,  -2.92913452,-2.42097122,  -2.53713842]]], dtype=float64)</pre></div></li></ul></div></li><li class='xr-section-item'><input id='section-9605edb5-5c2f-46f6-aa05-f8fcb1d964a1' class='xr-section-summary-in' type='checkbox' checked /><label for='section-9605edb5-5c2f-46f6-aa05-f8fcb1d964a1' class='xr-section-summary' title='Expand/collapse section'>Attributes: <span>(5)</span></label><div class='xr-section-inline-details'></div><div class='xr-section-details'><dl class='xr-attrs'><dt><span>created_at :</span></dt><dd>2026-11-25T23:04:38.252235+00:00</dd><dt><span>creation_library :</span></dt><dd>ArviZ</dd><dt><span>creation_library_version :</span></dt><dd>1.3.0</dd><dt><span>creation_library_language :</span></dt><dd>Python</dd><dt><span>sample_dims :</span></dt><dd>[&#x27;chain&#x27;, &#x27;draw&#x27;]</dd></dl></div></li></ul></div></div><div class='xr-group-box'><div class='xr-group-box-vline' style='height: 1.2em'></div><div class='xr-group-box-hline'></div><div class='xr-group-box-contents'><input id='group-8894b32b-7e9f-45ef-84df-d266425e3b04' type='checkbox' checked /><label for='group-8894b32b-7e9f-45ef-84df-d266425e3b04' title='Expand/collapse group'>/observed_data<span>(7)</span></label><ul class='xr-sections'><li class='xr-section-item'><input id='section-b457b580-5032-4150-8f7c-57a91f83d9ac' class='xr-section-summary-in' type='checkbox' disabled /><label for='section-b457b580-5032-4150-8f7c-57a91f83d9ac' class='xr-section-summary'>Dimensions:</label><div class='xr-section-inline-details'><ul class='xr-dim-list'><li><span class='xr-has-index'>observed.PN_dim_0</span>: 102</li></ul></div></li><li class='xr-section-item'><input id='section-340bdfad-6e56-4734-9765-2cf5c44a2447' class='xr-section-summary-in' type='checkbox' checked /><label for='section-340bdfad-6e56-4734-9765-2cf5c44a2447' class='xr-section-summary' title='Expand/collapse section'>Coordinates: <span>(1)</span></label><div class='xr-section-inline-details'></div><div class='xr-section-details'><ul class='xr-var-list'><li class='xr-var-item'><div class='xr-var-name'><span class='xr-has-index'>observed.PN_dim_0</span></div><div class='xr-var-dims'>(observed.PN_dim_0)</div><div class='xr-var-dtype'>int64</div><div class='xr-var-preview xr-preview'>0 1 2 3 4 5 ... 96 97 98 99 100 101</div><input id='attrs-2eec808b-e183-479b-986a-6dff60d626d6' class='xr-var-attrs-in' type='checkbox' disabled><label for='attrs-2eec808b-e183-479b-986a-6dff60d626d6' title='Show/Hide attributes'><svg class='icon xr-icon-file-text2'><use xlink:href='#icon-file-text2'></use></svg></label><input id='data-e957ce66-1e48-4165-b30c-9744d175555f' class='xr-var-data-in' type='checkbox'><label for='data-e957ce66-1e48-4165-b30c-9744d175555f' title='Show/Hide data repr'><svg class='icon xr-icon-database'><use xlink:href='#icon-database'></use></svg></label><div class='xr-var-attrs'><dl class='xr-attrs'></dl></div><div class='xr-var-data'><pre>array([  0,   1,   2,   3,   4,   5,   6,   7,   8,   9,  10,  11,  12,  13,14,  15,  16,  17,  18,  19,  20,  21,  22,  23,  24,  25,  26,  27,28,  29,  30,  31,  32,  33,  34,  35,  36,  37,  38,  39,  40,  41,42,  43,  44,  45,  46,  47,  48,  49,  50,  51,  52,  53,  54,  55,56,  57,  58,  59,  60,  61,  62,  63,  64,  65,  66,  67,  68,  69,70,  71,  72,  73,  74,  75,  76,  77,  78,  79,  80,  81,  82,  83,84,  85,  86,  87,  88,  89,  90,  91,  92,  93,  94,  95,  96,  97,98,  99, 100, 101])</pre></div></li></ul></div></li><li class='xr-section-item'><input id='section-3347a690-d163-463c-b875-e0ae0fb215ae' class='xr-section-summary-in' type='checkbox' checked /><label for='section-3347a690-d163-463c-b875-e0ae0fb215ae' class='xr-section-summary' title='Expand/collapse section'>Data variables: <span>(1)</span></label><div class='xr-section-inline-details'></div><div class='xr-section-details'><ul class='xr-var-list'><li class='xr-var-item'><div class='xr-var-name'><span>observed.PN</span></div><div class='xr-var-dims'>(observed.PN_dim_0)</div><div class='xr-var-dtype'>int64</div><div class='xr-var-preview xr-preview'>...</div><input id='attrs-8fbff034-6d42-4c9b-8623-915107a7ed44' class='xr-var-attrs-in' type='checkbox' disabled><label for='attrs-8fbff034-6d42-4c9b-8623-915107a7ed44' title='Show/Hide attributes'><svg class='icon xr-icon-file-text2'><use xlink:href='#icon-file-text2'></use></svg></label><input id='data-20470aa7-eb41-4dbc-9960-e658d167c200' class='xr-var-data-in' type='checkbox'><label for='data-20470aa7-eb41-4dbc-9960-e658d167c200' title='Show/Hide data repr'><svg class='icon xr-icon-database'><use xlink:href='#icon-database'></use></svg></label><div class='xr-var-attrs'><dl class='xr-attrs'></dl></div><div class='xr-var-data'><pre>Array([265, 227, 196, 209, 231, 253, 219, 199, 218, 222, 216, 221, 208,247, 254, 229, 216, 203, 214, 194, 212, 196, 190, 190, 221, 163,184, 159, 163, 136, 117, 139, 154, 110, 131, 145, 126, 123, 145,130,  95,  78,  94,  78,  72,  65,  75,  48,  43,  63,  65,  66,69,  68,  47,  43,  44,  42,  43,  62,  44,  46,  43,  74,  40,42,  43,  45,  42,  44,  44,  43,  44,  44,  41,  20,  20,  21,42,  21,  21,  22,  20,  20,  20,  22,  22,  20,  20,  21,  21,20,  21,  21,  21,  20,  21,  20,  20,  20,  20,  20],      dtype=int64)</pre></div></li></ul></div></li><li class='xr-section-item'><input id='section-8395ed0b-f64d-4af2-aa64-3b26213207bd' class='xr-section-summary-in' type='checkbox' checked /><label for='section-8395ed0b-f64d-4af2-aa64-3b26213207bd' class='xr-section-summary' title='Expand/collapse section'>Attributes: <span>(5)</span></label><div class='xr-section-inline-details'></div><div class='xr-section-details'><dl class='xr-attrs'><dt><span>created_at :</span></dt><dd>2026-11-25T23:04:38.252661+00:00</dd><dt><span>creation_library :</span></dt><dd>ArviZ</dd><dt><span>creation_library_version :</span></dt><dd>1.3.0</dd><dt><span>creation_library_language :</span></dt><dd>Python</dd><dt><span>sample_dims :</span></dt><dd>[]</dd></dl></div></li></ul></div></div></div></li></ul></div></div>
</div>
///

This object carries all the information we need about our fit : the posterior samples, the associated likelihood, posterior predictives and so on. They can be a bit tricky to manipulate at first, as they are based on the [`xarray`](https://docs.xarray.dev/en/stable/), but they provide a lot of flexibility to analyse the results of the fit.

## Trace plot
This visualization is useful to see the evolution of the parameters during the sampling process. It can be used to diagnose convergence issues. The ideal situation is when the chains are well mixed and randomly scattered around the target distribution. If instead, chains are stuck in some region of the parameter space, or show some trends, this might indicate that the sampler did not explore the full parameter space.

```python
import arviz as az
import matplotlib.pyplot as plt

az.plot_trace_dist(inference_data, compact=False)

plt.show()
```

/// html | div.result.nb-output

![](work_with_arviz_files/work_with_arviz_1.png)
///

However, this kind of plot can become messy pretty quickly if you work with numerous chains/walkers, which is what you **must do** when using Ensemble Samplers such as ESS or AIES. A general trick proposed by [Vehtari et al. (2019)](https://arxiv.org/abs/1903.08008) is to plot the rank of each sample in the global run instead of its value. This rank should be evenly spread across the steps if the chains are well mixed. This can be done using the `plot_rank_dist` function, which draws these ranks next to the distributions.

```python
az.plot_rank_dist(result_nuts.inference_data, compact=False)

plt.show()
```

/// html | div.result.nb-output

![](work_with_arviz_files/work_with_arviz_2.png)
///

A more quantitative way to assess the convergence of the chains is to use the `summary` function. This function provides a summary of the posterior distribution of the parameters, including the mean, the standard deviation, and the 89% equal-tailed interval.

```python
az.summary(result_nuts.inference_data.posterior)
```

/// html | div.result.nb-output

<div class="nb-html">
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>mean</th>
      <th>sd</th>
      <th>eti89_lb</th>
      <th>eti89_ub</th>
      <th>ess_bulk</th>
      <th>ess_tail</th>
      <th>r_hat</th>
      <th>mcse_mean</th>
      <th>mcse_sd</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>src.blackbodyrad_1.kT</th>
      <td>0.742</td>
      <td>0.033</td>
      <td>0.69</td>
      <td>0.79</td>
      <td>919</td>
      <td>1269</td>
      <td>1.00</td>
      <td>0.0011</td>
      <td>0.0008</td>
    </tr>
    <tr>
      <th>src.blackbodyrad_1.norm</th>
      <td>0.202</td>
      <td>0.034</td>
      <td>0.15</td>
      <td>0.26</td>
      <td>850</td>
      <td>1224</td>
      <td>1.00</td>
      <td>0.0012</td>
      <td>0.00095</td>
    </tr>
    <tr>
      <th>src.powerlaw_1.alpha</th>
      <td>2.025</td>
      <td>0.094</td>
      <td>1.9</td>
      <td>2.2</td>
      <td>804</td>
      <td>993</td>
      <td>1.00</td>
      <td>0.0033</td>
      <td>0.0024</td>
    </tr>
    <tr>
      <th>src.powerlaw_1.norm</th>
      <td>0.00026</td>
      <td>2.5e-05</td>
      <td>0.00022</td>
      <td>0.0003</td>
      <td>756</td>
      <td>935</td>
      <td>1.00</td>
      <td>9.2e-07</td>
      <td>6.5e-07</td>
    </tr>
    <tr>
      <th>src.tbabs_1.nh</th>
      <td>0.094</td>
      <td>0.026</td>
      <td>0.051</td>
      <td>0.13</td>
      <td>740</td>
      <td>863</td>
      <td>1.00</td>
      <td>0.00097</td>
      <td>0.00068</td>
    </tr>
  </tbody>
</table>
</div>
///

The `r_hat` column provides a measure of the split Gelman-Rubin statistic with rank normalisation. The closer this value is to 1, the better. A value larger than 1.01 points to convergence issues. This statistic can be directly computed using the `rhat` function, [see Vehtari et al. (2019)](https://arxiv.org/abs/1903.08008). The `ess` denotes the Effective Sample Size of the chains, which is a measure of the quality of the samples. The larger the better, in general, we want this value to be larger than 400 for a reliable estimate of the posterior distribution using the NUTS sampler with 1000 warmups and 1000 samples.

```python
rhat = az.rhat(result_nuts.inference_data.posterior)
rhat
```

/// html | div.result.nb-output

<div class="nb-html">
<div><svg style="position: absolute; width: 0; height: 0; overflow: hidden">
<defs>
<symbol id="icon-database" viewBox="0 0 32 32">
<path d="M16 0c-8.837 0-16 2.239-16 5v4c0 2.761 7.163 5 16 5s16-2.239 16-5v-4c0-2.761-7.163-5-16-5z"></path>
<path d="M16 17c-8.837 0-16-2.239-16-5v6c0 2.761 7.163 5 16 5s16-2.239 16-5v-6c0 2.761-7.163 5-16 5z"></path>
<path d="M16 26c-8.837 0-16-2.239-16-5v6c0 2.761 7.163 5 16 5s16-2.239 16-5v-6c0 2.761-7.163 5-16 5z"></path>
</symbol>
<symbol id="icon-file-text2" viewBox="0 0 32 32">
<path d="M28.681 7.159c-0.694-0.947-1.662-2.053-2.724-3.116s-2.169-2.030-3.116-2.724c-1.612-1.182-2.393-1.319-2.841-1.319h-15.5c-1.378 0-2.5 1.121-2.5 2.5v27c0 1.378 1.122 2.5 2.5 2.5h23c1.378 0 2.5-1.122 2.5-2.5v-19.5c0-0.448-0.137-1.23-1.319-2.841zM24.543 5.457c0.959 0.959 1.712 1.825 2.268 2.543h-4.811v-4.811c0.718 0.556 1.584 1.309 2.543 2.268zM28 29.5c0 0.271-0.229 0.5-0.5 0.5h-23c-0.271 0-0.5-0.229-0.5-0.5v-27c0-0.271 0.229-0.5 0.5-0.5 0 0 15.499-0 15.5 0v7c0 0.552 0.448 1 1 1h7v19.5z"></path>
<path d="M23 26h-14c-0.552 0-1-0.448-1-1s0.448-1 1-1h14c0.552 0 1 0.448 1 1s-0.448 1-1 1z"></path>
<path d="M23 22h-14c-0.552 0-1-0.448-1-1s0.448-1 1-1h14c0.552 0 1 0.448 1 1s-0.448 1-1 1z"></path>
<path d="M23 18h-14c-0.552 0-1-0.448-1-1s0.448-1 1-1h14c0.552 0 1 0.448 1 1s-0.448 1-1 1z"></path>
</symbol>
</defs>
</svg>
<style>/* CSS stylesheet for displaying xarray objects in notebooks */

:root {
  --xr-font-color0: var(
    --jp-content-font-color0,
    var(--pst-color-text-base rgba(0, 0, 0, 1))
  );
  --xr-font-color2: var(
    --jp-content-font-color2,
    var(--pst-color-text-base, rgba(0, 0, 0, 0.54))
  );
  --xr-font-color3: var(
    --jp-content-font-color3,
    var(--pst-color-text-base, rgba(0, 0, 0, 0.38))
  );
  --xr-border-color: var(
    --jp-border-color2,
    hsl(from var(--pst-color-on-background, white) h s calc(l - 10))
  );
  --xr-disabled-color: var(
    --jp-layout-color3,
    hsl(from var(--pst-color-on-background, white) h s calc(l - 40))
  );
  --xr-background-color: var(
    --jp-layout-color0,
    var(--pst-color-on-background, white)
  );
  --xr-background-color-row-even: var(
    --jp-layout-color1,
    hsl(from var(--pst-color-on-background, white) h s calc(l - 5))
  );
  --xr-background-color-row-odd: var(
    --jp-layout-color2,
    hsl(from var(--pst-color-on-background, white) h s calc(l - 15))
  );
}

html[theme="dark"],
html[data-theme="dark"],
body[data-theme="dark"],
body.vscode-dark {
  --xr-font-color0: var(
    --jp-content-font-color0,
    var(--pst-color-text-base, rgba(255, 255, 255, 1))
  );
  --xr-font-color2: var(
    --jp-content-font-color2,
    var(--pst-color-text-base, rgba(255, 255, 255, 0.54))
  );
  --xr-font-color3: var(
    --jp-content-font-color3,
    var(--pst-color-text-base, rgba(255, 255, 255, 0.38))
  );
  --xr-border-color: var(
    --jp-border-color2,
    hsl(from var(--pst-color-on-background, #111111) h s calc(l + 10))
  );
  --xr-disabled-color: var(
    --jp-layout-color3,
    hsl(from var(--pst-color-on-background, #111111) h s calc(l + 40))
  );
  --xr-background-color: var(
    --jp-layout-color0,
    var(--pst-color-on-background, #111111)
  );
  --xr-background-color-row-even: var(
    --jp-layout-color1,
    hsl(from var(--pst-color-on-background, #111111) h s calc(l + 5))
  );
  --xr-background-color-row-odd: var(
    --jp-layout-color2,
    hsl(from var(--pst-color-on-background, #111111) h s calc(l + 15))
  );
}

.xr-wrap {
  display: block !important;
  min-width: 300px;
  max-width: 700px;
  line-height: 1.6;
  padding-bottom: 4px;
}

.xr-text-repr-fallback {
  /* fallback to plain text repr when CSS is not injected (untrusted notebook) */
  display: none;
}

.xr-header {
  padding-top: 6px;
  padding-bottom: 6px;
}

.xr-header {
  border-bottom: solid 1px var(--xr-border-color);
  margin-bottom: 4px;
}

.xr-header > div,
.xr-header > ul {
  display: inline;
  margin-top: 0;
  margin-bottom: 0;
}

.xr-obj-type,
.xr-obj-name {
  margin-left: 2px;
  margin-right: 10px;
}

.xr-obj-type,
.xr-group-box-contents > label {
  color: var(--xr-font-color2);
  display: block;
}

.xr-sections {
  padding-left: 0 !important;
  display: grid;
  grid-template-columns: 150px auto auto 1fr 0 20px 0 20px;
  margin-block-start: 0;
  margin-block-end: 0;
}

.xr-section-item {
  display: contents;
}

.xr-section-item > input,
.xr-group-box-contents > input,
.xr-array-wrap > input {
  display: block;
  opacity: 0;
  height: 0;
  margin: 0;
}

.xr-section-item > input + label,
.xr-var-item > input + label {
  color: var(--xr-disabled-color);
}

.xr-section-item > input:enabled + label,
.xr-var-item > input:enabled + label,
.xr-array-wrap > input:enabled + label,
.xr-group-box-contents > input:enabled + label {
  cursor: pointer;
  color: var(--xr-font-color2);
}

.xr-section-item > input:focus-visible + label,
.xr-var-item > input:focus-visible + label,
.xr-array-wrap > input:focus-visible + label,
.xr-group-box-contents > input:focus-visible + label {
  outline: auto;
}

.xr-section-item > input:enabled + label:hover,
.xr-var-item > input:enabled + label:hover,
.xr-array-wrap > input:enabled + label:hover,
.xr-group-box-contents > input:enabled + label:hover {
  color: var(--xr-font-color0);
}

.xr-section-summary {
  grid-column: 1;
  color: var(--xr-font-color2);
  font-weight: 500;
  white-space: nowrap;
}

.xr-section-summary > em {
  font-weight: normal;
}

.xr-span-grid {
  grid-column-end: -1;
}

.xr-section-summary > span {
  display: inline-block;
  padding-left: 0.3em;
}

.xr-group-box-contents > input:checked + label > span {
  display: inline-block;
  padding-left: 0.6em;
}

.xr-section-summary-in:disabled + label {
  color: var(--xr-font-color2);
}

.xr-section-summary-in + label:before {
  display: inline-block;
  content: "►";
  font-size: 11px;
  width: 15px;
  text-align: center;
}

.xr-section-summary-in:disabled + label:before {
  color: var(--xr-disabled-color);
}

.xr-section-summary-in:checked + label:before {
  content: "▼";
}

.xr-section-summary-in:checked + label > span {
  display: none;
}

.xr-section-summary,
.xr-section-inline-details,
.xr-group-box-contents > label {
  padding-top: 4px;
}

.xr-section-inline-details {
  grid-column: 2 / -1;
}

.xr-section-details {
  grid-column: 1 / -1;
  margin-top: 4px;
  margin-bottom: 5px;
}

.xr-section-summary-in ~ .xr-section-details {
  display: none;
}

.xr-section-summary-in:checked ~ .xr-section-details {
  display: contents;
}

.xr-children {
  display: inline-grid;
  grid-template-columns: 100%;
  grid-column: 1 / -1;
  padding-top: 4px;
}

.xr-group-box {
  display: inline-grid;
  grid-template-columns: 0px 30px auto;
}

.xr-group-box-vline {
  grid-column-start: 1;
  border-right: 0.2em solid;
  border-color: var(--xr-border-color);
  width: 0px;
}

.xr-group-box-hline {
  grid-column-start: 2;
  grid-row-start: 1;
  height: 1em;
  width: 26px;
  border-bottom: 0.2em solid;
  border-color: var(--xr-border-color);
}

.xr-group-box-contents {
  grid-column-start: 3;
  padding-bottom: 4px;
}

.xr-group-box-contents > label::before {
  content: "📂";
  padding-right: 0.3em;
}

.xr-group-box-contents > input:checked + label::before {
  content: "📁";
}

.xr-group-box-contents > input:checked + label {
  padding-bottom: 0px;
}

.xr-group-box-contents > input:checked ~ .xr-sections {
  display: none;
}

.xr-group-box-contents > input + label > span {
  display: none;
}

.xr-group-box-ellipsis {
  font-size: 1.4em;
  font-weight: 900;
  color: var(--xr-font-color2);
  letter-spacing: 0.15em;
  cursor: default;
}

.xr-array-wrap {
  grid-column: 1 / -1;
  display: grid;
  grid-template-columns: 20px auto;
}

.xr-array-wrap > label {
  grid-column: 1;
  vertical-align: top;
}

.xr-preview {
  color: var(--xr-font-color3);
}

.xr-array-preview,
.xr-array-data {
  padding: 0 5px !important;
  grid-column: 2;
}

.xr-array-data,
.xr-array-in:checked ~ .xr-array-preview {
  display: none;
}

.xr-array-in:checked ~ .xr-array-data,
.xr-array-preview {
  display: inline-block;
}

.xr-dim-list {
  display: inline-block !important;
  list-style: none;
  padding: 0 !important;
  margin: 0;
}

.xr-dim-list li {
  display: inline-block;
  padding: 0;
  margin: 0;
}

.xr-dim-list:before {
  content: "(";
}

.xr-dim-list:after {
  content: ")";
}

.xr-dim-list li:not(:last-child):after {
  content: ",";
  padding-right: 5px;
}

.xr-has-index {
  font-weight: bold;
}

.xr-var-list,
.xr-var-item {
  display: contents;
}

.xr-var-item > div,
.xr-var-item label,
.xr-var-item > .xr-var-name span {
  background-color: var(--xr-background-color-row-even);
  border-color: var(--xr-background-color-row-odd);
  margin-bottom: 0;
  padding-top: 2px;
}

.xr-var-item > .xr-var-name:hover span {
  padding-right: 5px;
}

.xr-var-list > li:nth-child(odd) > div,
.xr-var-list > li:nth-child(odd) > label,
.xr-var-list > li:nth-child(odd) > .xr-var-name span {
  background-color: var(--xr-background-color-row-odd);
  border-color: var(--xr-background-color-row-even);
}

.xr-var-name {
  grid-column: 1;
}

.xr-var-dims {
  grid-column: 2;
}

.xr-var-dtype {
  grid-column: 3;
  text-align: right;
  color: var(--xr-font-color2);
}

.xr-var-preview {
  grid-column: 4;
}

.xr-index-preview {
  grid-column: 2 / 5;
  color: var(--xr-font-color2);
}

.xr-var-name,
.xr-var-dims,
.xr-var-dtype,
.xr-preview,
.xr-attrs dt {
  white-space: nowrap;
  overflow: hidden;
  text-overflow: ellipsis;
  padding-right: 10px;
}

.xr-var-name:hover,
.xr-var-dims:hover,
.xr-var-dtype:hover,
.xr-attrs dt:hover {
  overflow: visible;
  width: auto;
  z-index: 1;
}

.xr-var-attrs,
.xr-var-data,
.xr-index-data {
  display: none;
  border-top: 2px dotted var(--xr-background-color);
  padding-bottom: 20px !important;
  padding-top: 10px !important;
}

.xr-var-attrs-in + label,
.xr-var-data-in + label,
.xr-index-data-in + label {
  padding: 0 1px;
}

.xr-var-attrs-in:checked ~ .xr-var-attrs,
.xr-var-data-in:checked ~ .xr-var-data,
.xr-index-data-in:checked ~ .xr-index-data {
  display: block;
}

.xr-var-data > table {
  float: right;
}

.xr-var-data > pre,
.xr-index-data > pre,
.xr-var-data > table > tbody > tr {
  background-color: transparent !important;
}

.xr-var-name span,
.xr-var-data,
.xr-index-name div,
.xr-index-data,
.xr-attrs {
  padding-left: 25px !important;
}

.xr-attrs,
.xr-var-attrs,
.xr-var-data,
.xr-index-data {
  grid-column: 1 / -1;
}

dl.xr-attrs {
  padding: 0;
  margin: 0;
  display: grid;
  grid-template-columns: 125px auto;
}

.xr-attrs dt,
.xr-attrs dd {
  padding: 0;
  margin: 0;
  float: left;
  padding-right: 10px;
  width: auto;
}

.xr-attrs dt {
  font-weight: normal;
  grid-column: 1;
}

.xr-attrs dt:hover span {
  display: inline-block;
  background: var(--xr-background-color);
  padding-right: 10px;
}

.xr-attrs dd {
  grid-column: 2;
  white-space: pre-wrap;
  word-break: break-all;
}

.xr-icon-database,
.xr-icon-file-text2,
.xr-no-icon {
  display: inline-block;
  vertical-align: middle;
  width: 1em;
  height: 1.5em !important;
  stroke-width: 0;
  stroke: currentColor;
  fill: currentColor;
}

.xr-var-attrs-in:checked + label > .xr-icon-file-text2,
.xr-var-data-in:checked + label > .xr-icon-database,
.xr-index-data-in:checked + label > .xr-icon-database {
  color: var(--xr-font-color0);
  filter: drop-shadow(1px 1px 5px var(--xr-font-color2));
  stroke-width: 0.8px;
}
</style><pre class='xr-text-repr-fallback'>&lt;xarray.DataTree &#x27;posterior&#x27;&gt;
Group: /posterior
    Dimensions:                  ()
    Data variables:
        src.blackbodyrad_1.kT    float64 8B 1.003
        src.blackbodyrad_1.norm  float64 8B 1.004
        src.powerlaw_1.alpha     float64 8B 1.004
        src.powerlaw_1.norm      float64 8B 1.004
        src.tbabs_1.nh           float64 8B 1.004</pre><div class='xr-wrap' style='display:none'><div class='xr-header'><div class='xr-obj-type'>xarray.DataTree</div><div class='xr-obj-name'>&#x27;posterior&#x27;</div></div><ul class='xr-sections'><li class='xr-section-item'><input id='section-ff355b94-6341-487d-9c7d-ca800d6bacef' class='xr-section-summary-in' type='checkbox' disabled /><label for='section-ff355b94-6341-487d-9c7d-ca800d6bacef' class='xr-section-summary'>Dimensions:</label><div class='xr-section-inline-details'></div></li><li class='xr-section-item'><input id='section-eb41aa32-ae8f-41af-92d8-f2376478aff3' class='xr-section-summary-in' type='checkbox' checked /><label for='section-eb41aa32-ae8f-41af-92d8-f2376478aff3' class='xr-section-summary' title='Expand/collapse section'>Data variables: <span>(5)</span></label><div class='xr-section-inline-details'></div><div class='xr-section-details'><ul class='xr-var-list'><li class='xr-var-item'><div class='xr-var-name'><span>src.blackbodyrad_1.kT</span></div><div class='xr-var-dims'>()</div><div class='xr-var-dtype'>float64</div><div class='xr-var-preview xr-preview'>1.003</div><input id='attrs-d2d5dc66-fd2e-4012-9270-6eb5d3b4a1f6' class='xr-var-attrs-in' type='checkbox' disabled><label for='attrs-d2d5dc66-fd2e-4012-9270-6eb5d3b4a1f6' title='Show/Hide attributes'><svg class='icon xr-icon-file-text2'><use xlink:href='#icon-file-text2'></use></svg></label><input id='data-273146b9-f135-4a11-aafc-661c7c834578' class='xr-var-data-in' type='checkbox'><label for='data-273146b9-f135-4a11-aafc-661c7c834578' title='Show/Hide data repr'><svg class='icon xr-icon-database'><use xlink:href='#icon-database'></use></svg></label><div class='xr-var-attrs'><dl class='xr-attrs'></dl></div><div class='xr-var-data'><pre>array(1.00315404)</pre></div></li><li class='xr-var-item'><div class='xr-var-name'><span>src.blackbodyrad_1.norm</span></div><div class='xr-var-dims'>()</div><div class='xr-var-dtype'>float64</div><div class='xr-var-preview xr-preview'>1.004</div><input id='attrs-df2f408b-2b6f-4a80-8a6b-49668748fccd' class='xr-var-attrs-in' type='checkbox' disabled><label for='attrs-df2f408b-2b6f-4a80-8a6b-49668748fccd' title='Show/Hide attributes'><svg class='icon xr-icon-file-text2'><use xlink:href='#icon-file-text2'></use></svg></label><input id='data-102aa30a-1aa3-4e5e-abe5-74a7d03991e9' class='xr-var-data-in' type='checkbox'><label for='data-102aa30a-1aa3-4e5e-abe5-74a7d03991e9' title='Show/Hide data repr'><svg class='icon xr-icon-database'><use xlink:href='#icon-database'></use></svg></label><div class='xr-var-attrs'><dl class='xr-attrs'></dl></div><div class='xr-var-data'><pre>array(1.00379075)</pre></div></li><li class='xr-var-item'><div class='xr-var-name'><span>src.powerlaw_1.alpha</span></div><div class='xr-var-dims'>()</div><div class='xr-var-dtype'>float64</div><div class='xr-var-preview xr-preview'>1.004</div><input id='attrs-6aa5d411-d487-4a13-8c1b-b1a8383774e1' class='xr-var-attrs-in' type='checkbox' disabled><label for='attrs-6aa5d411-d487-4a13-8c1b-b1a8383774e1' title='Show/Hide attributes'><svg class='icon xr-icon-file-text2'><use xlink:href='#icon-file-text2'></use></svg></label><input id='data-c6bc7e68-fff4-4047-afb9-422577699210' class='xr-var-data-in' type='checkbox'><label for='data-c6bc7e68-fff4-4047-afb9-422577699210' title='Show/Hide data repr'><svg class='icon xr-icon-database'><use xlink:href='#icon-database'></use></svg></label><div class='xr-var-attrs'><dl class='xr-attrs'></dl></div><div class='xr-var-data'><pre>array(1.00445206)</pre></div></li><li class='xr-var-item'><div class='xr-var-name'><span>src.powerlaw_1.norm</span></div><div class='xr-var-dims'>()</div><div class='xr-var-dtype'>float64</div><div class='xr-var-preview xr-preview'>1.004</div><input id='attrs-80d82300-d581-44a3-9b76-7083b9a0b16c' class='xr-var-attrs-in' type='checkbox' disabled><label for='attrs-80d82300-d581-44a3-9b76-7083b9a0b16c' title='Show/Hide attributes'><svg class='icon xr-icon-file-text2'><use xlink:href='#icon-file-text2'></use></svg></label><input id='data-01091cc0-83ba-439a-9f4a-0006cda45a7d' class='xr-var-data-in' type='checkbox'><label for='data-01091cc0-83ba-439a-9f4a-0006cda45a7d' title='Show/Hide data repr'><svg class='icon xr-icon-database'><use xlink:href='#icon-database'></use></svg></label><div class='xr-var-attrs'><dl class='xr-attrs'></dl></div><div class='xr-var-data'><pre>array(1.00388871)</pre></div></li><li class='xr-var-item'><div class='xr-var-name'><span>src.tbabs_1.nh</span></div><div class='xr-var-dims'>()</div><div class='xr-var-dtype'>float64</div><div class='xr-var-preview xr-preview'>1.004</div><input id='attrs-d47e83ab-b781-42af-9697-a73a92a6c7f8' class='xr-var-attrs-in' type='checkbox' disabled><label for='attrs-d47e83ab-b781-42af-9697-a73a92a6c7f8' title='Show/Hide attributes'><svg class='icon xr-icon-file-text2'><use xlink:href='#icon-file-text2'></use></svg></label><input id='data-19183aed-e7f6-4c64-9428-ba5e4db366da' class='xr-var-data-in' type='checkbox'><label for='data-19183aed-e7f6-4c64-9428-ba5e4db366da' title='Show/Hide data repr'><svg class='icon xr-icon-database'><use xlink:href='#icon-database'></use></svg></label><div class='xr-var-attrs'><dl class='xr-attrs'></dl></div><div class='xr-var-data'><pre>array(1.00432657)</pre></div></li></ul></div></li></ul></div></div>
</div>
///

```python
ess = az.ess(result_nuts.inference_data.posterior)
ess
```

/// html | div.result.nb-output

<div class="nb-html">
<div><svg style="position: absolute; width: 0; height: 0; overflow: hidden">
<defs>
<symbol id="icon-database" viewBox="0 0 32 32">
<path d="M16 0c-8.837 0-16 2.239-16 5v4c0 2.761 7.163 5 16 5s16-2.239 16-5v-4c0-2.761-7.163-5-16-5z"></path>
<path d="M16 17c-8.837 0-16-2.239-16-5v6c0 2.761 7.163 5 16 5s16-2.239 16-5v-6c0 2.761-7.163 5-16 5z"></path>
<path d="M16 26c-8.837 0-16-2.239-16-5v6c0 2.761 7.163 5 16 5s16-2.239 16-5v-6c0 2.761-7.163 5-16 5z"></path>
</symbol>
<symbol id="icon-file-text2" viewBox="0 0 32 32">
<path d="M28.681 7.159c-0.694-0.947-1.662-2.053-2.724-3.116s-2.169-2.030-3.116-2.724c-1.612-1.182-2.393-1.319-2.841-1.319h-15.5c-1.378 0-2.5 1.121-2.5 2.5v27c0 1.378 1.122 2.5 2.5 2.5h23c1.378 0 2.5-1.122 2.5-2.5v-19.5c0-0.448-0.137-1.23-1.319-2.841zM24.543 5.457c0.959 0.959 1.712 1.825 2.268 2.543h-4.811v-4.811c0.718 0.556 1.584 1.309 2.543 2.268zM28 29.5c0 0.271-0.229 0.5-0.5 0.5h-23c-0.271 0-0.5-0.229-0.5-0.5v-27c0-0.271 0.229-0.5 0.5-0.5 0 0 15.499-0 15.5 0v7c0 0.552 0.448 1 1 1h7v19.5z"></path>
<path d="M23 26h-14c-0.552 0-1-0.448-1-1s0.448-1 1-1h14c0.552 0 1 0.448 1 1s-0.448 1-1 1z"></path>
<path d="M23 22h-14c-0.552 0-1-0.448-1-1s0.448-1 1-1h14c0.552 0 1 0.448 1 1s-0.448 1-1 1z"></path>
<path d="M23 18h-14c-0.552 0-1-0.448-1-1s0.448-1 1-1h14c0.552 0 1 0.448 1 1s-0.448 1-1 1z"></path>
</symbol>
</defs>
</svg>
<style>/* CSS stylesheet for displaying xarray objects in notebooks */

:root {
  --xr-font-color0: var(
    --jp-content-font-color0,
    var(--pst-color-text-base rgba(0, 0, 0, 1))
  );
  --xr-font-color2: var(
    --jp-content-font-color2,
    var(--pst-color-text-base, rgba(0, 0, 0, 0.54))
  );
  --xr-font-color3: var(
    --jp-content-font-color3,
    var(--pst-color-text-base, rgba(0, 0, 0, 0.38))
  );
  --xr-border-color: var(
    --jp-border-color2,
    hsl(from var(--pst-color-on-background, white) h s calc(l - 10))
  );
  --xr-disabled-color: var(
    --jp-layout-color3,
    hsl(from var(--pst-color-on-background, white) h s calc(l - 40))
  );
  --xr-background-color: var(
    --jp-layout-color0,
    var(--pst-color-on-background, white)
  );
  --xr-background-color-row-even: var(
    --jp-layout-color1,
    hsl(from var(--pst-color-on-background, white) h s calc(l - 5))
  );
  --xr-background-color-row-odd: var(
    --jp-layout-color2,
    hsl(from var(--pst-color-on-background, white) h s calc(l - 15))
  );
}

html[theme="dark"],
html[data-theme="dark"],
body[data-theme="dark"],
body.vscode-dark {
  --xr-font-color0: var(
    --jp-content-font-color0,
    var(--pst-color-text-base, rgba(255, 255, 255, 1))
  );
  --xr-font-color2: var(
    --jp-content-font-color2,
    var(--pst-color-text-base, rgba(255, 255, 255, 0.54))
  );
  --xr-font-color3: var(
    --jp-content-font-color3,
    var(--pst-color-text-base, rgba(255, 255, 255, 0.38))
  );
  --xr-border-color: var(
    --jp-border-color2,
    hsl(from var(--pst-color-on-background, #111111) h s calc(l + 10))
  );
  --xr-disabled-color: var(
    --jp-layout-color3,
    hsl(from var(--pst-color-on-background, #111111) h s calc(l + 40))
  );
  --xr-background-color: var(
    --jp-layout-color0,
    var(--pst-color-on-background, #111111)
  );
  --xr-background-color-row-even: var(
    --jp-layout-color1,
    hsl(from var(--pst-color-on-background, #111111) h s calc(l + 5))
  );
  --xr-background-color-row-odd: var(
    --jp-layout-color2,
    hsl(from var(--pst-color-on-background, #111111) h s calc(l + 15))
  );
}

.xr-wrap {
  display: block !important;
  min-width: 300px;
  max-width: 700px;
  line-height: 1.6;
  padding-bottom: 4px;
}

.xr-text-repr-fallback {
  /* fallback to plain text repr when CSS is not injected (untrusted notebook) */
  display: none;
}

.xr-header {
  padding-top: 6px;
  padding-bottom: 6px;
}

.xr-header {
  border-bottom: solid 1px var(--xr-border-color);
  margin-bottom: 4px;
}

.xr-header > div,
.xr-header > ul {
  display: inline;
  margin-top: 0;
  margin-bottom: 0;
}

.xr-obj-type,
.xr-obj-name {
  margin-left: 2px;
  margin-right: 10px;
}

.xr-obj-type,
.xr-group-box-contents > label {
  color: var(--xr-font-color2);
  display: block;
}

.xr-sections {
  padding-left: 0 !important;
  display: grid;
  grid-template-columns: 150px auto auto 1fr 0 20px 0 20px;
  margin-block-start: 0;
  margin-block-end: 0;
}

.xr-section-item {
  display: contents;
}

.xr-section-item > input,
.xr-group-box-contents > input,
.xr-array-wrap > input {
  display: block;
  opacity: 0;
  height: 0;
  margin: 0;
}

.xr-section-item > input + label,
.xr-var-item > input + label {
  color: var(--xr-disabled-color);
}

.xr-section-item > input:enabled + label,
.xr-var-item > input:enabled + label,
.xr-array-wrap > input:enabled + label,
.xr-group-box-contents > input:enabled + label {
  cursor: pointer;
  color: var(--xr-font-color2);
}

.xr-section-item > input:focus-visible + label,
.xr-var-item > input:focus-visible + label,
.xr-array-wrap > input:focus-visible + label,
.xr-group-box-contents > input:focus-visible + label {
  outline: auto;
}

.xr-section-item > input:enabled + label:hover,
.xr-var-item > input:enabled + label:hover,
.xr-array-wrap > input:enabled + label:hover,
.xr-group-box-contents > input:enabled + label:hover {
  color: var(--xr-font-color0);
}

.xr-section-summary {
  grid-column: 1;
  color: var(--xr-font-color2);
  font-weight: 500;
  white-space: nowrap;
}

.xr-section-summary > em {
  font-weight: normal;
}

.xr-span-grid {
  grid-column-end: -1;
}

.xr-section-summary > span {
  display: inline-block;
  padding-left: 0.3em;
}

.xr-group-box-contents > input:checked + label > span {
  display: inline-block;
  padding-left: 0.6em;
}

.xr-section-summary-in:disabled + label {
  color: var(--xr-font-color2);
}

.xr-section-summary-in + label:before {
  display: inline-block;
  content: "►";
  font-size: 11px;
  width: 15px;
  text-align: center;
}

.xr-section-summary-in:disabled + label:before {
  color: var(--xr-disabled-color);
}

.xr-section-summary-in:checked + label:before {
  content: "▼";
}

.xr-section-summary-in:checked + label > span {
  display: none;
}

.xr-section-summary,
.xr-section-inline-details,
.xr-group-box-contents > label {
  padding-top: 4px;
}

.xr-section-inline-details {
  grid-column: 2 / -1;
}

.xr-section-details {
  grid-column: 1 / -1;
  margin-top: 4px;
  margin-bottom: 5px;
}

.xr-section-summary-in ~ .xr-section-details {
  display: none;
}

.xr-section-summary-in:checked ~ .xr-section-details {
  display: contents;
}

.xr-children {
  display: inline-grid;
  grid-template-columns: 100%;
  grid-column: 1 / -1;
  padding-top: 4px;
}

.xr-group-box {
  display: inline-grid;
  grid-template-columns: 0px 30px auto;
}

.xr-group-box-vline {
  grid-column-start: 1;
  border-right: 0.2em solid;
  border-color: var(--xr-border-color);
  width: 0px;
}

.xr-group-box-hline {
  grid-column-start: 2;
  grid-row-start: 1;
  height: 1em;
  width: 26px;
  border-bottom: 0.2em solid;
  border-color: var(--xr-border-color);
}

.xr-group-box-contents {
  grid-column-start: 3;
  padding-bottom: 4px;
}

.xr-group-box-contents > label::before {
  content: "📂";
  padding-right: 0.3em;
}

.xr-group-box-contents > input:checked + label::before {
  content: "📁";
}

.xr-group-box-contents > input:checked + label {
  padding-bottom: 0px;
}

.xr-group-box-contents > input:checked ~ .xr-sections {
  display: none;
}

.xr-group-box-contents > input + label > span {
  display: none;
}

.xr-group-box-ellipsis {
  font-size: 1.4em;
  font-weight: 900;
  color: var(--xr-font-color2);
  letter-spacing: 0.15em;
  cursor: default;
}

.xr-array-wrap {
  grid-column: 1 / -1;
  display: grid;
  grid-template-columns: 20px auto;
}

.xr-array-wrap > label {
  grid-column: 1;
  vertical-align: top;
}

.xr-preview {
  color: var(--xr-font-color3);
}

.xr-array-preview,
.xr-array-data {
  padding: 0 5px !important;
  grid-column: 2;
}

.xr-array-data,
.xr-array-in:checked ~ .xr-array-preview {
  display: none;
}

.xr-array-in:checked ~ .xr-array-data,
.xr-array-preview {
  display: inline-block;
}

.xr-dim-list {
  display: inline-block !important;
  list-style: none;
  padding: 0 !important;
  margin: 0;
}

.xr-dim-list li {
  display: inline-block;
  padding: 0;
  margin: 0;
}

.xr-dim-list:before {
  content: "(";
}

.xr-dim-list:after {
  content: ")";
}

.xr-dim-list li:not(:last-child):after {
  content: ",";
  padding-right: 5px;
}

.xr-has-index {
  font-weight: bold;
}

.xr-var-list,
.xr-var-item {
  display: contents;
}

.xr-var-item > div,
.xr-var-item label,
.xr-var-item > .xr-var-name span {
  background-color: var(--xr-background-color-row-even);
  border-color: var(--xr-background-color-row-odd);
  margin-bottom: 0;
  padding-top: 2px;
}

.xr-var-item > .xr-var-name:hover span {
  padding-right: 5px;
}

.xr-var-list > li:nth-child(odd) > div,
.xr-var-list > li:nth-child(odd) > label,
.xr-var-list > li:nth-child(odd) > .xr-var-name span {
  background-color: var(--xr-background-color-row-odd);
  border-color: var(--xr-background-color-row-even);
}

.xr-var-name {
  grid-column: 1;
}

.xr-var-dims {
  grid-column: 2;
}

.xr-var-dtype {
  grid-column: 3;
  text-align: right;
  color: var(--xr-font-color2);
}

.xr-var-preview {
  grid-column: 4;
}

.xr-index-preview {
  grid-column: 2 / 5;
  color: var(--xr-font-color2);
}

.xr-var-name,
.xr-var-dims,
.xr-var-dtype,
.xr-preview,
.xr-attrs dt {
  white-space: nowrap;
  overflow: hidden;
  text-overflow: ellipsis;
  padding-right: 10px;
}

.xr-var-name:hover,
.xr-var-dims:hover,
.xr-var-dtype:hover,
.xr-attrs dt:hover {
  overflow: visible;
  width: auto;
  z-index: 1;
}

.xr-var-attrs,
.xr-var-data,
.xr-index-data {
  display: none;
  border-top: 2px dotted var(--xr-background-color);
  padding-bottom: 20px !important;
  padding-top: 10px !important;
}

.xr-var-attrs-in + label,
.xr-var-data-in + label,
.xr-index-data-in + label {
  padding: 0 1px;
}

.xr-var-attrs-in:checked ~ .xr-var-attrs,
.xr-var-data-in:checked ~ .xr-var-data,
.xr-index-data-in:checked ~ .xr-index-data {
  display: block;
}

.xr-var-data > table {
  float: right;
}

.xr-var-data > pre,
.xr-index-data > pre,
.xr-var-data > table > tbody > tr {
  background-color: transparent !important;
}

.xr-var-name span,
.xr-var-data,
.xr-index-name div,
.xr-index-data,
.xr-attrs {
  padding-left: 25px !important;
}

.xr-attrs,
.xr-var-attrs,
.xr-var-data,
.xr-index-data {
  grid-column: 1 / -1;
}

dl.xr-attrs {
  padding: 0;
  margin: 0;
  display: grid;
  grid-template-columns: 125px auto;
}

.xr-attrs dt,
.xr-attrs dd {
  padding: 0;
  margin: 0;
  float: left;
  padding-right: 10px;
  width: auto;
}

.xr-attrs dt {
  font-weight: normal;
  grid-column: 1;
}

.xr-attrs dt:hover span {
  display: inline-block;
  background: var(--xr-background-color);
  padding-right: 10px;
}

.xr-attrs dd {
  grid-column: 2;
  white-space: pre-wrap;
  word-break: break-all;
}

.xr-icon-database,
.xr-icon-file-text2,
.xr-no-icon {
  display: inline-block;
  vertical-align: middle;
  width: 1em;
  height: 1.5em !important;
  stroke-width: 0;
  stroke: currentColor;
  fill: currentColor;
}

.xr-var-attrs-in:checked + label > .xr-icon-file-text2,
.xr-var-data-in:checked + label > .xr-icon-database,
.xr-index-data-in:checked + label > .xr-icon-database {
  color: var(--xr-font-color0);
  filter: drop-shadow(1px 1px 5px var(--xr-font-color2));
  stroke-width: 0.8px;
}
</style><pre class='xr-text-repr-fallback'>&lt;xarray.DataTree &#x27;posterior&#x27;&gt;
Group: /posterior
    Dimensions:                  ()
    Data variables:
        src.blackbodyrad_1.kT    float64 8B 919.8
        src.blackbodyrad_1.norm  float64 8B 850.2
        src.powerlaw_1.alpha     float64 8B 804.8
        src.powerlaw_1.norm      float64 8B 756.7
        src.tbabs_1.nh           float64 8B 740.7</pre><div class='xr-wrap' style='display:none'><div class='xr-header'><div class='xr-obj-type'>xarray.DataTree</div><div class='xr-obj-name'>&#x27;posterior&#x27;</div></div><ul class='xr-sections'><li class='xr-section-item'><input id='section-89172c27-2f61-4573-a55f-4a54ca7479c2' class='xr-section-summary-in' type='checkbox' disabled /><label for='section-89172c27-2f61-4573-a55f-4a54ca7479c2' class='xr-section-summary'>Dimensions:</label><div class='xr-section-inline-details'></div></li><li class='xr-section-item'><input id='section-8d30f70c-888e-4dfd-b075-63ae9ebe0fa3' class='xr-section-summary-in' type='checkbox' checked /><label for='section-8d30f70c-888e-4dfd-b075-63ae9ebe0fa3' class='xr-section-summary' title='Expand/collapse section'>Data variables: <span>(5)</span></label><div class='xr-section-inline-details'></div><div class='xr-section-details'><ul class='xr-var-list'><li class='xr-var-item'><div class='xr-var-name'><span>src.blackbodyrad_1.kT</span></div><div class='xr-var-dims'>()</div><div class='xr-var-dtype'>float64</div><div class='xr-var-preview xr-preview'>919.8</div><input id='attrs-b4c62974-8a56-4a0f-9849-0ee6c6009b8b' class='xr-var-attrs-in' type='checkbox' disabled><label for='attrs-b4c62974-8a56-4a0f-9849-0ee6c6009b8b' title='Show/Hide attributes'><svg class='icon xr-icon-file-text2'><use xlink:href='#icon-file-text2'></use></svg></label><input id='data-5800df36-e64b-45d1-a6bd-94dd9aaef9e8' class='xr-var-data-in' type='checkbox'><label for='data-5800df36-e64b-45d1-a6bd-94dd9aaef9e8' title='Show/Hide data repr'><svg class='icon xr-icon-database'><use xlink:href='#icon-database'></use></svg></label><div class='xr-var-attrs'><dl class='xr-attrs'></dl></div><div class='xr-var-data'><pre>array(919.80283733)</pre></div></li><li class='xr-var-item'><div class='xr-var-name'><span>src.blackbodyrad_1.norm</span></div><div class='xr-var-dims'>()</div><div class='xr-var-dtype'>float64</div><div class='xr-var-preview xr-preview'>850.2</div><input id='attrs-8e65f5a6-b27a-4ce3-90b9-653104652e8f' class='xr-var-attrs-in' type='checkbox' disabled><label for='attrs-8e65f5a6-b27a-4ce3-90b9-653104652e8f' title='Show/Hide attributes'><svg class='icon xr-icon-file-text2'><use xlink:href='#icon-file-text2'></use></svg></label><input id='data-bcc8d159-2860-4b9e-aaf9-c4372a1baa54' class='xr-var-data-in' type='checkbox'><label for='data-bcc8d159-2860-4b9e-aaf9-c4372a1baa54' title='Show/Hide data repr'><svg class='icon xr-icon-database'><use xlink:href='#icon-database'></use></svg></label><div class='xr-var-attrs'><dl class='xr-attrs'></dl></div><div class='xr-var-data'><pre>array(850.23977809)</pre></div></li><li class='xr-var-item'><div class='xr-var-name'><span>src.powerlaw_1.alpha</span></div><div class='xr-var-dims'>()</div><div class='xr-var-dtype'>float64</div><div class='xr-var-preview xr-preview'>804.8</div><input id='attrs-8e038107-c182-4eaf-ab80-e71ffdbe7716' class='xr-var-attrs-in' type='checkbox' disabled><label for='attrs-8e038107-c182-4eaf-ab80-e71ffdbe7716' title='Show/Hide attributes'><svg class='icon xr-icon-file-text2'><use xlink:href='#icon-file-text2'></use></svg></label><input id='data-da8c4e8b-98fa-423a-a221-470764c079ae' class='xr-var-data-in' type='checkbox'><label for='data-da8c4e8b-98fa-423a-a221-470764c079ae' title='Show/Hide data repr'><svg class='icon xr-icon-database'><use xlink:href='#icon-database'></use></svg></label><div class='xr-var-attrs'><dl class='xr-attrs'></dl></div><div class='xr-var-data'><pre>array(804.79894253)</pre></div></li><li class='xr-var-item'><div class='xr-var-name'><span>src.powerlaw_1.norm</span></div><div class='xr-var-dims'>()</div><div class='xr-var-dtype'>float64</div><div class='xr-var-preview xr-preview'>756.7</div><input id='attrs-88304bf6-5a8c-4eba-a65e-ca71292b140d' class='xr-var-attrs-in' type='checkbox' disabled><label for='attrs-88304bf6-5a8c-4eba-a65e-ca71292b140d' title='Show/Hide attributes'><svg class='icon xr-icon-file-text2'><use xlink:href='#icon-file-text2'></use></svg></label><input id='data-5ece7908-3c0c-48a4-b292-8d322e04d1b0' class='xr-var-data-in' type='checkbox'><label for='data-5ece7908-3c0c-48a4-b292-8d322e04d1b0' title='Show/Hide data repr'><svg class='icon xr-icon-database'><use xlink:href='#icon-database'></use></svg></label><div class='xr-var-attrs'><dl class='xr-attrs'></dl></div><div class='xr-var-data'><pre>array(756.69561405)</pre></div></li><li class='xr-var-item'><div class='xr-var-name'><span>src.tbabs_1.nh</span></div><div class='xr-var-dims'>()</div><div class='xr-var-dtype'>float64</div><div class='xr-var-preview xr-preview'>740.7</div><input id='attrs-b7dbe511-61eb-4e51-aa7b-320026a53641' class='xr-var-attrs-in' type='checkbox' disabled><label for='attrs-b7dbe511-61eb-4e51-aa7b-320026a53641' title='Show/Hide attributes'><svg class='icon xr-icon-file-text2'><use xlink:href='#icon-file-text2'></use></svg></label><input id='data-07c70835-dd19-4a16-a322-68b68ef7fc96' class='xr-var-data-in' type='checkbox'><label for='data-07c70835-dd19-4a16-a322-68b68ef7fc96' title='Show/Hide data repr'><svg class='icon xr-icon-database'><use xlink:href='#icon-database'></use></svg></label><div class='xr-var-attrs'><dl class='xr-attrs'></dl></div><div class='xr-var-data'><pre>array(740.69152239)</pre></div></li></ul></div></li></ul></div></div>
</div>
///

## Pair plot

This visualization is useful to see the correlation between the parameters. The ideal situation is when the parameters are uncorrelated, because strong correlations slow the sampler down.

```python
az.plot_pair(result_nuts.inference_data)

plt.show()
```

/// html | div.result.nb-output

![](work_with_arviz_files/work_with_arviz_3.png)
///

Take a look at [`arviz`'s documentation](https://python.arviz.org/en/stable/examples/index.html) to see what else you can do with this library.
