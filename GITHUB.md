# Repository 15 on GitHub

**Input Rank and Activation Degree in Rational Network Compression**  
Repository [`gabrielguimaraessani/rational-network-compression`](https://github.com/gabrielguimaraessani/rational-network-compression) · Release tag `v1.0.0`

This repository holds release v1.0.0 of research series 15. The paper, figures, code and data are distributed under [CC BY 4.0](LICENSE). The commands assume a Linux shell, Git, GitHub CLI and Python 3.12. Keep the hidden files, including `.github/`. The distributed scripts perform no upload.

## 1. Verify locally

Open a terminal inside `rational-network-compression`. See [REPRODUCIBILITY.md](REPRODUCIBILITY.md) for prerequisites and the full run.

```sh
sha256sum -c SHA256SUMS
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
sh check.sh
```

The PDF is ready to read. To test a rebuild, run `sh build-paper.sh` in a separate copy with the documented TeX packages. Rebuilding can change metadata and the file hash.

## 2. Metadata and license

`CITATION.cff` describes the computational material and records the license and repository. `CITATION.bib` describes the manuscript. `.zenodo.json` holds the archival metadata for the Zenodo record. Add DOI links to the citation files only after a DOI has been assigned. If the version changes, synchronize the PDF source, README, citations, release notes and tag. Rebuild the PDF after editing the manuscript. The frozen teacher arrays keep the provenance statement given in the README and in the manuscript: their original training history is unavailable.

## 3. Release v1.0.0

The release commit is on `main` and carries the annotated tag `v1.0.0`. The GitHub release attaches the PDF, the source archive `rational-network-compression-v1.0.0.zip` and the checksum file `rational-network-compression-v1.0.0.sha256`.

```sh
git clone https://github.com/gabrielguimaraessani/rational-network-compression.git
cd rational-network-compression
git checkout v1.0.0
sha256sum -c SHA256SUMS
```

For a subsequent version use a fresh tag. Do not replace an archived release in place.

## Zenodo record

The manuscript is deposited on Zenodo as a publication of type preprint, with author Gabriel Magalhães Nunes Guimarães, ORCID 0000-0001-6289-2233, version 1.0.0 and license CC-BY-4.0. The record links to the `v1.0.0` tag of this repository.

## Maintenance after edits

Run inside the Git working tree. Review the staged paths first. The helper reads the tracked file list and hashes the working files. Stage all intended edits before using it and resolve any unstaged changes. Keep the temporary output outside this repository.

```sh
git add -A
git status --short
python -B manifest.py > ../rational-network-compression.sums && mv ../rational-network-compression.sums SHA256SUMS
git add SHA256SUMS
sha256sum -c SHA256SUMS
sh check.sh
git diff --exit-code
git diff --cached --stat
```

Review and commit the staged changes before tagging. The shell commands use GNU `sha256sum`. On macOS the comparable checksum command is `shasum -a 256 -c SHA256SUMS`. The Linux CPU protocol has its own platform requirements where applicable.

## Official documentation

[Create a repository](https://cli.github.com/manual/gh_repo_create) · [Create a release](https://cli.github.com/manual/gh_release_create) · [Citation files](https://docs.github.com/en/repositories/managing-your-repositorys-settings-and-features/customizing-your-repository/about-citation-files) · [Licensing](https://docs.github.com/en/repositories/managing-your-repositorys-settings-and-features/customizing-your-repository/licensing-a-repository) · [Zenodo software metadata](https://help.zenodo.org/docs/vcs/describe-software/zenodo-json/)
