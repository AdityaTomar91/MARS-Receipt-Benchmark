# Repeated groups in document recognition · 29 December 2026

Dated public analysis plan. This is not an independent registration. The Portuguese scores and the transcription results of prior studies are known. Those comparisons are exploratory. The new image analyses evaluate fixed settings.

## Scope and endpoints

* Use only public inputs with local computation. Never release individual examples, scores, model checkpoints or grouping keys.
* Primary receipt population: the existing Portuguese data with seller tax IDs and the fixed 345-page PP-OCRv4 choice fit. Use all 415 other pages, retaining seller identity. Reuse the historical 101/26 group check as descriptive. Keep the training sellers fixed.
* Independent grouped benchmark: use the NIST Special Database 19 by-writer digit release if retrievable. Use actual writer keys. Subsample at most 32 digits per writer uniformly before fitting. Split sorted writers using NumPy default_rng(61003), first 40% rounded down to training. Fit a small supervised convolutional digit classifier on normalized images for five epochs with Adam at 0.001. No check-set tuning. Use the maximum softmax score and the top class. The all-class candidate set has recall one. This is a separate handwriting task.
* Japanese image sensitivity: run Tesseract Japanese and English in single-block mode on all eight JaWildText receipt shards. Use numeric token runs with no semantic cue columns, no supplied polygons, and no corrections from the text annotations. Apply the same record exclusions and name grouping as the v5 plan. Fit the fixed choice model on shard zero. These proxy groups have no verified seller guarantee.
* For the new grouped benchmarks use the first 65% of remaining groups rounded down for calibration, the rest for checking. Seed 61004 for NIST, 50173 for Japan. Also run 1,000 permutations per corpus from seed 61005 with the same counts. Reuse sellers across permutations only. Compare methods on paired allocations.

## Primary contrast

At 10% conditional error and 5% test size, compare the monitored seller-level adaptive bet to an exact binomial test using one uniformly sampled page per group. Report mean check coverage including abstentions, paired differences, fraction of splits issuing a rule and the observed check exceedance fraction among nonempty checks. Include 5% and 20% as sensitivities. These check exceedances do not estimate false-certification probability in an unknown population. The primary contrast is descriptive, with no presumption of superiority. Use fixed cutoffs from 0.9 through 0 in steps of 0.1 and stop at the first failure. Compare pooled pages, fixed mixture and applicable published procedures. Distinguish exact implementations, adaptations and methods with different targets.

## Dependence and simulations

For sellers with at least two accepted pages estimate same-seller error correlation by comparing the probability that both members of a uniformly sampled ordered pair are wrong to the squared marginal error probability. Weight eligible sellers equally. Report counts, undefined estimates and 2,000 seller resamples for the full feasible cohort and cutoff 0.9. Use the full feasible estimate as a simulation anchor, clipping to [0,1] for a shared-error mixture. If unidentified, report this and keep only the grid. Simulate 10,000 trials at the 10% target with true risk 2.5% or 10.5%, four pages per seller, 60% acceptance, and a dependence grid from independence to perfect copying. Compare power and unsafe issuance on known populations. Include grouping perturbations as sensitivities. Report whether performance depends on within-group diversity.

The workload ceiling uses the same sampling weights as risk. Report effective coverage and disclose selection, label and sampling assumptions. Retain unsuccessful outcomes. Record deviations and separate subsequent diagnostic analyses.
