# Selective extraction under a limited review budget

31 December 2026. This is a public analysis note for a retrospective extension. All three image collections have been used before. This GitHub timestamp is not an independent registration. No new personal receipt data or human responses are used. The previous internal review stays private.

## Question and endpoints

A batch service selects the highest scoring half of all eligible pages, rounded down, for total extraction. Every selected page has at least one proposal. The remaining pages are deferred. On at most one in ten selected pages (rounded down), the service can display up to three distinct amounts. Which scores identify errors that the displayed alternatives could correct?

Compare ranking by the sum of the fitted probabilities of ranks two and three with ranking by low top probability. Use the same selected pages, budget and candidates. Report a uniform-random comparator by exact expectation. The primary contrast is the number of additional recoverable mistakes per 100 selected pages, averaged across two outer repetitions. A positive value favors alternative mass. An ideal check only fixes an incorrect first proposal when its reference is in the shortlist. It never harms a correct proposal. These are potential corrections. No reviewer accuracy, labor or savings are observed.

## Data and method

Use all eligible Portuguese images with PP-OCRv4, SROIE after the v5 grayscale deduplication with English Tesseract, and pooled eligible JaWildText images in the prior image split with multilingual PP-OCRv5, semantic cues off. Group by seller tax number, normalized company or store name respectively. Use a second Portuguese pipeline with historical Tesseract as a diagnostic. Retain v4's two repetitions of five outer folds (2601, 2602) and three inner group folds, six regularization settings and mean validation AURC criterion. Use stable order for ties. Refit the choice model for each outer fold. Check the Portuguese predictions against v4. Also compare six leaf counts for LightGBM. Refit and evaluation never use a group's own labels in producing that group's predictions.

Resample intact groups 5,000 times with replacement per stream, seeds 91001 to 91004 in the order above. Recreate the page and review budgets on every draw. Keep the two repetitions paired. Give pointwise 95% percentile limits and Bonferroni percentile limits across the three primary contrasts. Test no additional models for superiority. Treat the intervals as approximate and conditional on fitted scores. Show both repetition estimates, count zero-opportunity draws and report nonpositive or ambiguous findings.

## Supporting analyses

Report the candidate floor, excess selection and wrong choices at 25%, 50% and 80% workload and the attainable endpoint. Evaluate a sharp binary-error bound with up to b replacements of selected pages and h ideal shortlist checks. Use 0%, 1%, 5% and 10% replacement budgets for a sensitivity analysis. Verify the bound by exhaustive enumeration on small batches. All additional workload, shortlist and model comparisons are descriptive. Retain the v4 fixed-workload and integrated summaries, v5 three-field, network and interval experiments, and the v7 Japanese image pipeline. Separate all earlier experiments by their original protocols. Keep seller risk calibration secondary.

Only code, instructions, this note and aggregate results are intended for publication. No source documents, individual predictions, group identifiers, group rows, papers or deposit drafts.
