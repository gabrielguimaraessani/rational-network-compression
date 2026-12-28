# Input Rank and Activation Degree in Rational Network Compression

**Research series 15 · Experimental report · v1.0.0 · 28 December 2026**  
Gabriel Magalhães Nunes Guimarães · [ORCID](https://orcid.org/0000-0001-6289-2233)

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25727470.svg)](https://doi.org/10.5281/zenodo.25727470)

This version (v1.0.0) is archived on Zenodo. Version DOI: [10.5281/zenodo.25727470](https://doi.org/10.5281/zenodo.25727470). Concept DOI (all versions): [10.5281/zenodo.25727469](https://doi.org/10.5281/zenodo.25727469). Zenodo record: https://zenodo.org/records/25727470

[Read the report](rational-network-compression.pdf) · [LaTeX](paper/main.tex) · [Reproduce the study](REPRODUCIBILITY.md) · [Repository guide](GITHUB.md)

## What accounts for the speedup?

Twenty related classifiers use rational hidden units. We fit compressed students to the logits of the frozen dense networks on scikit-learn Digits. The experiment varies input rank, output representation and denominator power. A same-rank control isolates the incremental change from lowering the power after joint refitting.

| Archived result for rank 16, denominator power 3 | Value |
|---|---:|
| Fewer scalar parameters than the dense teachers | 43.41% |
| Median paired speedup over dense teachers | 1.425× |
| Median paired speedup over power 4 at rank 16 | 1.0066× |
| Changed top classes | 0 / 7,200 |
| Pairs with at least one absolute logit error above 0.10 | 7,090 / 7,200 |

![Paired CPU comparisons and incremental gain at fixed rank](figures/cpu.png)

Each of the 360 test images appears in 20 model comparisons. The measured agreement describes fidelity to teacher predictions on these images. The study gives no zero-error guarantee over the input domain. The speedups concern a single-threaded warm-cache CPU benchmark. The interquartile interval for the incremental gain at rank 16 includes zero.

## Quick check

From this directory on Linux with Python 3.12 and a C++17-capable `g++`, run the following commands.

```sh
sha256sum -c SHA256SUMS
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
sh check.sh
```

Use `sh check.sh --no-cpu` for Python-only replay. Run `sh reproduce.sh ../run-paper-15` to refit the students and time them on the local CPU in a new directory.

| Material | Contents |
|---|---|
| [Input arrays](data/) | 20 frozen teachers and indices for the 1,077 / 360 / 360 split |
| [Methods](bench/BENCH.md) | Fitting objectives, controls, storage and error metrics |
| [Fit results](bench/panel.csv) | 79 configurations per teacher, 1,580 rows in total |
| [Fitted arrays](bench/models/) | 120 students for the six timed configurations |
| [Inference kernel](cpu/kernel.cpp) | Single-thread C++17 implementation |
| [Timing protocol](cpu/CPU.md) | Paired speed ratios, measurement scope and compiler options |
| [Raw trials](cpu/runs/) | 4,620 observations and their machine settings |
| [Summary](cpu/summary.csv) | Compiled inference errors, parameter savings and paired timings |

## Scope and attribution

The reproducible starting point is the set of frozen teacher weights. Their original training history is unavailable. Results may depend on the processor and compiler. The experiment does not establish performance on large language models or on independent datasets.

The programs load [Digits from scikit-learn](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html), derived from Alpaydin and Kaynak's [Optical Recognition of Handwritten Digits](https://doi.org/10.24432/C50P49). The images are supplied through the installed dependency. See [CITATION.cff](CITATION.cff) for the software and [CITATION.bib](CITATION.bib) for the manuscript. This is release v1.0.0. The paper, figures, code and data in this release are distributed under [CC BY 4.0](LICENSE).
