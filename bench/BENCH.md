# Empirical study of input rank, output rank and numerator refitting

The twenty supplied networks come from four related sources, each with widths 32, 48, 64, 96 and 128. The test compares the student against the **original dense teacher** throughout. In particular, the errors include any change to the input map. A separate study certifying selected reductions on a fixed map has a different objective. All results here are empirical. No classification labels are used in fitting or scoring.

Run **python -B panel.py** to regenerate the study and **python -B replay.py** to test the stored variants. The latter can run by itself on the distributed arrays. Both commands use Python with NumPy, SciPy, pandas and scikit-learn. The scripts read the original networks and the split from the sibling data directory. They use the [scikit-learn Digits data](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html), with each of 64 pixel values divided by 16. The archived split has 1,077 fit, 360 validation and 360 test images. The test subset is held out for this distillation step. The teachers may have seen these images, and related experiments have used the same dataset. Independent replication on new networks and new data is needed for a general claim.

## Reproducibility and metrics

The file panel.csv gives 1,580 cases, one per network and setting. The file summary.csv gives 79 aggregate settings. Each uses 7,200 model–image pairs and 72,000 scalar test logits. The pairs are correlated. The main metrics use the fitted parameters in float64 and float64 arithmetic.

* **rmse** is the root mean squared deviation over all logits. The prefix train or val indicates a different split. The unprefixed metric is on test images. **contrast_rmse** removes the mean across ten logits from each row of the error before scoring, so it ignores a shift shared by all classes.
* **peak** is the largest absolute logit deviation in the held-out split. **above_010** counts pairs for which at least one logit error exceeds 0.10.
* **flips** counts differences in the top-scoring class relative to the original teacher, and **agree_pct** is agreement as a percentage. This metric does not use true labels. For a logit error vector $e$, the teacher's best class stays strictly best if its original gap over the runner-up exceeds $\max(e)-\min(e)$. The percentage passing this sufficient test is **margin_safe_pct**. It is computed on sampled inputs only.
* **stored32** and **pivot32** replay the ordinary and compact layouts after rounding all stored arrays to binary32, still evaluating in float64. The drift fields measure RMS change relative to the corresponding unrounded student. Rounding during actual binary32 operations is outside these columns.
* The directory models contains 120 fitting results at ranks 8, 16 and 24 for joint3 and joint4 with unrestricted output. Each array file includes A, B, b, V, Q and d in binary32. Evaluate $t=XAB+b$, then $h_j=P_j(t_j)/(1+t_j^2)^{D}$ and $Y=hV+d$. Each row of Q holds the $2D$ coefficients of $P_j$ in ascending degree. The input scale is already in A. The replay evaluates the original and converted polynomials by explicit powers, checks all 120 stored size counts, and compares RMSE and changes in top class to the stored32 columns.

## Input and output geometry

A teacher computes $T=(XW+b)/2$, followed by hidden responses with $D=4$ and a ten-dimensional affine readout. Input rank 0 denotes the original dense map. For rank $r$ take the leading $r$ right singular vectors of the fit-centered T as rows of B. Use $A=WB^\top/2$ and reset the intercept so the fit mean of T is preserved. This is a rank-r approximation of the fit preactivations. Its loss is distinct from the final logit loss.

For a matrix H of student responses, center H and the teacher output Y using the fit subset. Write $V_0=H^+Y$ using those centered fit rows and $M=HV_0$. An output rank $q$ uses $V=V_0U_qU_q^\top$, where the columns of $U_q$ are the leading right singular vectors of M. This solves the fit problem for fixed H. Indeed, for any candidate W, the squared Frobenius loss splits orthogonally into the residual of unconstrained least squares and $\|M-HW\|_F^2$. Truncating the singular values of M gives a best rank-q fit in that column space, realized by V. The output bias restores the fit mean. Output 10 means unrestricted, stored as a single full matrix. Outputs 9, 8, 6 and 4 are learned low-rank projections.

The special output **contrast9** fixes a zero-sum subspace across classes. Take the first nine columns of $V_0(I-\mathbf1\mathbf1^\top/10)$, then recover the tenth response as the negative sum of those nine, before adding a full bias. This projection of the centered prediction preserves all pairwise logit differences of the unrestricted fit in real arithmetic. Hence it preserves its softmax and top class exactly. Joint refitting after projection can change the scalar profiles and therefore the contrasts. An exact output projection by itself is distinct from the reported joint fit.

The field **floor** is a retrospective lower bound for raw test RMSE using any fixed rank-q output map and arbitrary upstream responses. Let $Y_c$ be the column-centered test output matrix. The bound is
$$
\sqrt{\sum_{k>q}\sigma_k(Y_c)^2/(10N_{\rm test})}.
$$
The centered student output has rank at most q, so singular-value truncation gives the bound even for a student allowed to fit on test. This bound is used only for evaluation. For contrast9 the bound is instead the standard deviation across images of the mean within each teacher row, since the predicted row mean must be constant. Neither bound constrains top-class agreement directly.

## Hidden responses and matched controls

* **frozen4** uses the truncated input coordinates, untouched rational profiles and the untouched original readout and bias.
* **original4** uses the same four-power profiles, refitting the readout and bias by the procedure above.
* **scalar3** reduces every unit to three powers. For each affine input t, fit its original rational response evaluated at the current t using centered real and imaginary parts of $z^k$, $z=(t-i)/(t+i)$ and $1\le k\le3$. Each profile uses its own least squares fit with penalty $10^{-9}$ times squared coefficient norm, added to the mean squared error. Then refit the readout and bias.
* **joint3** starts from scalar3, holds its readout fixed and jointly adjusts six profile coefficients per unit against the original dense teacher. **joint4** provides a matched tuning control for output 10. It starts from original4 and adjusts eight profile coefficients per unit against the same teacher, with the same penalty grid.

For either joint fit, stack the centered features for all units into Z. Repeat each row of the fixed readout once per feature to form R. If the fit-centered prediction error to be corrected is E, minimize
$$
N_{\rm fit}^{-1}\|E-Z\,\mathrm{diag}(\delta)R\|_F^2 + \lambda\|\delta\|_2^2.
$$
The unpenalized Gram matrix before normalization is $(Z^\top Z)\odot(RR^\top)$. The right hand side is the row sum of $(Z^\top E)\odot R$. Validation RMSE selects $\lambda$ from $10^{-6},10^{-4},10^{-2},1$, or an unchanged fit. Each student uses one output bias across all images. This is one update at fixed readout, without iterative alternation or end-to-end optimization.

No trigonometric feature is needed at inference. The identity $(1+t^2)^D z^k=(t-i)^{2k}(1+t^2)^{D-k}$ converts each feature to a real polynomial numerator after taking real or imaginary parts. Subtract the feature's value at infinity, folding the constant into the output bias. The result has degree less than $2D$. The code checks the reconstructed centered profiles.

## Ordinary and compact storage

The original panel has 122,376 scalar slots, counting all input, output, activation and bias arrays. An input rank r costs $r(64+n)$ linear weights instead of $64n$ for width n. Each changed activation saves two slots. **saving_pct** compares totals over the 20 networks, so some individual narrow models can grow. The ordinary rank-q readout layout uses $nq+10q$ slots, except the unrestricted matrix with $10n$ and contrast9 with $9n$. Parameter counts exclude headers, code, buffers, packing and reconstruction costs.

A learned factorization $V=LR$ admits more compact storage. Choose q pivot output columns J with largest absolute determinant of $R_J$ among all column choices. Store $V_J$ plus $C=R_J^{-1}R_{J^c}$. Recover the other columns as $V_J C$. Each entry of C has absolute value at most one, since Cramer's rule replaces one pivot column and the denominator has maximal absolute determinant. This uses $nq+q(10-q)$ scalar slots. The columns pivot_bytes and pivot_saving_pct count four bytes per scalar plus one byte per learned low-rank model for the column subset, which has at most 252 possibilities. Width and rank are assumed known in both layouts. A smaller array count is not a timing measurement.

## Selected outcomes

For dense input with original4, learned output rank 8 has RMSE 0.68784 against a lower bound of 0.68120. Rank 9 has RMSE 0.08075 against 0.07943. Its ordinary layout increases the panel size by 0.27%. The pivot layout saves 1.05%. The fixed contrast9 layout saves 1.20%, with raw RMSE 0.47444 and contrast RMSE below $2\times10^{-14}$.

At unrestricted output, the joint3 fit improved RMSE over scalar3 on 77 of the 80 input-map and model combinations. At input rank 8 it also beats original4 in all 20 networks. Against the matched joint4 tuning control, joint3 wins only seven of those twenty cases. Pooled rank-8 RMSE is 0.54657 versus 0.54635. The main advantage of reducing the activation degree here is a further 2.41 percentage points of storage savings.

At input rank 16, joint3 saves 43.41% of scalar slots versus the dense teacher and changes zero top classes in 7,200 pairs. Nevertheless 7,090 pairs exceed 0.10 on at least one logit. The peak absolute error is 1.10379. This illustrates why agreement, average error and a uniform tolerance must be assessed separately.
