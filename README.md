# cyc-gbm
A package for the Cyclic Gradient Boosting Machine algorithm. For the (pre-print) paper describing the algorithm, see [here](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=4352505).

## Installation
You can install the package using pip:
```bash
pip install cyc-gbm
```
Alternatively, you can install the package from source.
This will also include a pipeline for reproducing the results in the paper:

```bash
git clone https://github.com/henningzakrisson/cyc-gbm.git
cd cyc-gbm
uv sync
```

To also install the numerical illustration dependencies:
```bash
uv sync --extra numerical-illustration
```

## Usage example
Fitting the mean and (log) sigma parameters of a normal distribution to a simulated dataset:

```python
import numpy as np
from cyc_gbm import CyclicalGradientBooster
from sklearn.model_selection import train_test_split

# Simulate data
X = np.random.normal(size=(1000, 2))
mu = X[:, 0] + 10 * (X[:, 1] > 0)
sigma = np.exp(3 - 2 * (X[:, 0] > 0))
y = np.random.normal(mu, sigma)

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

# Fit model
model = CyclicalGradientBooster(
   distribution='normal',
   learning_rate=0.1,
   n_estimators=[26, 34],
   min_samples_split = 2,
   min_samples_leaf=20,
   max_depth=2,

)
model.fit(X_train, y_train)

# Evaluate
loss = model.distribution.loss(y=y_test, z=model.predict(X_test)).sum()
print(f'negative log likelihood: {loss}')
```

## Experimental: Categorical feature support

The base learner in `cyc-gbm` is scikit-learn's `DecisionTreeRegressor`, which
does not support native categorical splits in any released scikit-learn
version up to 1.9.1.
[scikit-learn #33354](https://github.com/scikit-learn/scikit-learn/pull/33354)
adds this functionality. It was merged in July 2026 but has not been released
yet. **Once it is released, this workaround will no longer be required.**

To use categorical features, install scikit-learn from the PR branch, pinned
to a fixed commit so that runs are reproducible:

```bash
uv pip install "scikit-learn @ git+https://github.com/adam2392/scikit-learn.git@32ec6ba7b19ef771729eb4da390133e73941aaaa" --reinstall-package scikit-learn
```

`--reinstall-package scikit-learn` replaces only scikit-learn. Avoid
`--force-reinstall`, which also reinstalls numpy, scipy and the other
dependencies, possibly at versions other than those pinned in `pyproject.toml`.

> **Note:** This builds scikit-learn from source (C/Cython compilation) and
> requires a C compiler. On macOS this is included in the Xcode Command Line
> Tools (`xcode-select --install`); on Linux install `gcc`/`g++` from your
> package manager. The build takes roughly 5–15 minutes. To revert to the stable
> release, run:
> ```bash
> uv pip install scikit-learn==1.8.0 --reinstall-package scikit-learn
> ```

After installing the PR branch, use `uv run --no-sync` instead of `uv run`.
Plain `uv run` re-syncs dependencies from `pyproject.toml` and will downgrade
scikit-learn back to `1.8.0`, undoing the workaround.

This is experimental and depends on a development branch of scikit-learn. The
released API may differ from the PR branch.

## Reproducing the real data example

The real data example uses the French MTPL data (`freMTPL2`) and needs the
scikit-learn fork from the section above. From the repository root:

```bash
uv sync --python 3.12 --extra numerical-illustration
uv pip install "scikit-learn @ git+https://github.com/adam2392/scikit-learn.git@32ec6ba7b19ef771729eb4da390133e73941aaaa" --reinstall-package scikit-learn

# downloads freMTPL2 from OpenML (needs internet access) and writes
# data/freMTPL2_counts.csv and data/freMTPL2_severity.csv
uv run --no-sync python -m numerical_illustration.prepare_real_data

uv run --no-sync python -m numerical_illustration --config numerical_illustration/configs/real_neg_bin.yaml
uv run --no-sync python -m numerical_illustration --config numerical_illustration/configs/real_gamma.yaml
```

Results are written to `data/results/<config name>/<run id>/`. Run the commands
from the repository root, since the config paths are relative to it.

To repeat a run on new random train/test splits, set `bootstrap.n_bootstraps`
in the config. The repetitions run in parallel (`n_jobs: -1` uses all cores).

## Reproducing the figures

The figures are made from a finished run. Each plot script takes a small YAML
file that points at the run directory, and writes a PNG and a pgfplots `.tex`
file that the paper includes. For example, the binned response plot for the
Beta Prime simulation:

```yaml
# beta_prime_plot.yaml
results_dir: data/results/<run id>
distribution: beta_prime
models: [gbm, cgbm]
bias_adjustment: false
```

```bash
uv run --extra numerical-illustration python -m numerical_illustration.plots.binned_response_plot --config beta_prime_plot.yaml
```

(Use `uv run --no-sync` instead if you installed the scikit-learn fork above.)

The concentration curves are made with
`numerical_illustration.plots.concentration_curve_plot`, whose YAML lists one
entry per dataset under `datasets`. See `BinnedResponsePlotConfig` and
`ConcentrationCurvePlotConfig` in `numerical_illustration/plots/` for all
options.
The tables in the paper are assembled from the CSV files written to the run
directory.

## Contact
If you have any questions, feel free to contact me [here](mailto:henning.zakrisson@gmail.com).
