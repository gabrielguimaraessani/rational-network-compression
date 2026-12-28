# Input Rank and Activation Degree in Rational Network Compression

Experimental report · Research series 15 · v1.0.0

The archive contains 20 frozen teachers, split indices, the complete panel of 1,580 fits, 120 students, a C++17 inference kernel and 4,620 timing observations. Rank 16 with power 3 used 43.41% fewer coefficients and ran at a median 1.425 times the dense teacher speed on the archived CPU. The matched comparison with power 4 at the same rank gave a median speed ratio of 1.0066.

The comparison measures agreement with teachers, including logit errors. It starts from frozen arrays whose initial training history is unavailable. Treat the timings as local measurements.

The source archive includes the English manuscript, figures and replay instructions. Verify the files with `sha256sum -c SHA256SUMS` from the repository root and follow `REPRODUCIBILITY.md`. Cite the manuscript using `CITATION.bib` and the software using `CITATION.cff`.

Author — Gabriel Magalhães Nunes Guimarães · ORCID 0000-0001-6289-2233

License — CC BY 4.0

Repository — https://github.com/gabrielguimaraessani/rational-network-compression
