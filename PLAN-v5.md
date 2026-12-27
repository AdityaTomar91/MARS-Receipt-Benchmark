# Japanese receipt check · 27 December 2026

This is a dated GitHub analysis plan. It has no independent registration. The first shard and earlier public studies informed design. At drafting, only the file manifest has been retrieved for shards 1 through 7.

## Question and endpoint

Does a fixed in-domain model pass a seller-level 10% selective error test and reach at least 30% equal-group coverage with observed conditional error at most 10% on separate Japanese groups? Require a passing cutoff and a nonempty check set. Report each criterion even on failure. This descriptive replication threshold does not establish a population guarantee. The 5% and 20% targets and other tests are secondary.

## Input and separation

Use all eight receipt_kie shards at llm-jp/jawildtext revision 627ca7ea7c224ffe1accff8737991fc2240784fa. Fit only on the previously seen shard 0. Use the supplied polygon text and geometry, without field pointers or answer text as predictors. This is a transcription study. Normalize references by NFKC and strip surrounding yen and whitespace. Retain one numeric total and a nonempty store name, grouped by NFKC, case folding and whitespace removal. Remove duplicate image IDs in shard and row order and exclude stores seen during training from the remaining shards. Assign sorted remaining names by NumPy default_rng(50173) permutation, first floor(0.65 times number of groups) for calibration, all remaining groups for checking. Never split a normalized name. These names are proxies. Independent business identity and independence from pretraining cannot be assumed.

## Fixed procedure

Normalize geometry against polygon extents. Split text into numeric runs and context, mapping Japanese total, tax, cash and change markers to the existing cue features. Use the existing 17-feature choice model, zero missing logit and 0.0015 penalty. Score by the highest candidate probability and reject empty lists. No tuning on the new shards. At cutoffs 0.9, 0.8, ..., 0, write a and e for the accepted and accepted-wrong fractions within each seller. For each q, use factors 1 + b(q a − e)/(1 − q). Before each seller, set b to one minus the previous smoothed conditional error divided by q, clipped to [0.05,0.95]. Start with 40 pseudo-acceptances at q/4. Update from the cumulative fractional counts. Pass a cutoff at the first wealth crossing of 20, using the calibration permutation only. Take the last consecutive passing cutoff from the start or abstain. Report check pages, accepted and wrong counts, equal-group coverage, conditional risk, candidate recall and its implied coverage ceiling. A check estimate exceeding q is distinct from a false population certificate.

## Disclosure

No retuning or replacement of failed outcomes. Secondary comparisons include exact binomial, one page per group, Hoeffding–Bentkus, the previous fixed mixture and conformal risk control. Report any deviations. Retain recognized content, document decisions and identifiers locally. Release code and aggregates only.
