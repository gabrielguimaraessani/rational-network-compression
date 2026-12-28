# Reproducing the compression experiment

Use the repository root as the working directory. The archived experiment used Linux, Python 3.12, a C++17 compiler and one CPU thread. The CPU runs record compiler, flags, affinity, hardware and seeds in `cpu/runs/environment*.json`. Exact package versions are in `requirements.txt`. Keep Python assertions enabled.

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
sh check.sh
```

The Python dependencies include the 1,797 images of scikit-learn Digits. After installation, the scripts use local files only. CPU replay requires `g++` and Linux. For the checks that need only Python, use `sh check.sh --no-cpu`.

## Checking the archived evidence

The check script uses temporary storage for compilation and leaves the research files unchanged.

1. `check_tables.py` validates the ordered image data and disjoint fit, validation and test indices by digest. It checks the complete grid of 1,580 fits, reconstructs all 79 pooled rows, checks 140 compiled accuracy records against the corresponding stored-array errors and drift, and recomputes the six CPU comparison rows from 4,620 timing observations. Speedups use per-model paired ratios after pooling 33 timings of each variant.
2. `bench/replay.py` evaluates all 120 saved student models on the 360 test images. It reads the binary32 parameters in binary64 arithmetic, checks their slot counts, and verifies the archived stored-parameter RMSE and class changes. Test labels are unnecessary. The reference is the original dense model.
3. The default check builds the single-thread CPU kernel in a temporary directory and evaluates each model in binary32. It checks finite predictions and a maximum absolute deviation below 0.005 from the same stored coefficients evaluated independently in binary64. The CPU replay prints a grouped table whose first numeric column is the square root of the mean squared error. It performs no timing trials. Exact bitwise equality across compilers and processors is unnecessary for this check.

The remaining fit configurations have archived per-model metrics. To recompute them from the frozen teachers, run the full study.

## New fit and timing run

Supply a new directory with an existing parent. The script stops if that directory already exists. This example creates a sibling of the repository.

```sh
sh reproduce.sh ../run-paper-15
sh ../run-paper-15/check.sh
```

The runner copies the original dense arrays, split and executable study code into the destination. It fits the students, replays the 120 stored variants, runs timing seeds 432, 433 and 434, and verifies the new summaries. A failed run leaves its partial output available for inspection. Use a different directory for the next attempt. The script creates no repository, tag or upload.

| Files within the new directory | Interpretation |
|---|---|
| `bench/panel.csv`, `bench/summary.csv` | Per-model and pooled fit results |
| `bench/models/*.npz` | Fitted binary32 weights for the six timed student configurations per teacher |
| `cpu/accuracy.csv` | Local binary32 prediction metrics against dense teacher logits |
| `cpu/runs/` | Raw timed trials and execution environment for each seed |
| `cpu/summary.csv` | Local medians, quartiles, paired ratios and error counts |

The supplied models are frozen starting points. The archive reproduces compression from these weights onward. It does not reconstruct their initial training or show that the original teachers were trained without the distillation test images. Each test image contributes to 20 related comparisons.

For comparisons across machines, use matching rows of the two summary tables. Differences in linear algebra libraries can affect model fits and occasionally change penalty selection. Local timings reflect hardware, code generation, scheduling and cache behavior. Compare the distribution of paired ratios and report the local environment. The archived durations are observations, not pass thresholds. The checked-in paper and figures describe the archived measurements and remain unchanged after a new run.

See [Fitting and metrics](bench/BENCH.md) and [CPU protocol](cpu/CPU.md) for the objectives, baselines and measurement details.

## Figures and typesetting

The following commands overwrite the rendered files. Use a working copy after verifying the archived hashes.

```sh
python -B figures.py
sh build-paper.sh
```

The figures use the timing and accuracy tables in the directory holding the plotting script. To plot your own full run separately, use `cp figures.py ../run-paper-15/` and `python -B ../run-paper-15/figures.py`. Review the axis limits when your hardware differs. The archived plots use fixed scales for the original machine.

The build uses the checked-in PDF figures and three pdfLaTeX passes in a temporary directory. On Debian or Ubuntu the dependencies include `texlive-latex-base`, `texlive-latex-recommended`, `texlive-latex-extra`, `texlive-fonts-recommended` and `lmodern`. The bibliography is in the source. PDF metadata may change on rebuild.
