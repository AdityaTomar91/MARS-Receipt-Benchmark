# Version 2 analysis plan

Written before computing v2 outcomes. The v1 corpus, split and scores were already known. This is an internal plan, not a public preregistration.

1. H1. On the original 219 Portuguese test pages, does allowing split and signed numbers, whole values and grouping symbols change exact candidate recall? Use the same cached OCR for a paired parser comparison.
2. H2. On the 760 eligible pages, does a gradient-boosted tree reduce wrong totals relative to the local linear choice score at half coverage? Use two five-fold seller partitions with seeds 2601 and 2602. Average paired results over repeats. Use a paired seller refit bootstrap and report uncertainty. Report paired exact McNemar tests on the first repeat as a sensitivity analysis. Adjust the two primary tests using Holm at 5%.
3. H3. In randomized loopback failure trials does an enforced idempotency key reduce duplicate records relative to unrestricted writes? Count successful records as well as duplicates. This is a separate engineering experiment.

Secondary checks include full risk-coverage curves, fixed budgets, denominator sensitivity for missing seller IDs, optional OCR-based type proxies, external English receipts, a theoretical decomposition, seller conformal calibration, and frozen versus locally adapted document features. New OCR is expensive. Take the first 64 held-out IDs in hash order for native-resolution runs with two additional engines and first 16 for generative smoke tests. Never choose pages by OCR quality or model outcomes. Keep exclusions and failed decodes visible.

No real approval histories or human-study records are available. Exclude the previous-file and gold-relative limits from v2 evidence. Describe a consent-dependent pilot and break-even analysis only. Never release direct identifiers, individual predictions or private inputs.

## Dated amendment, 23 December 2026, before processing the other 155 with PP-OCRv4

After seeing a gain on the first 64, run the identical PP-OCRv4 settings on the remaining 155 original test pages. Do not change model, features, parameters or threshold rule. Compare the expanded parser on the two OCR streams, including paired seller intervals for availability and errors among the top floor(n/2) scored pages. Keep the initial 64, remaining 155 and pooled results distinct. The pages do not overlap but some sellers can occur in both parts. This is an exploratory extension on a known corpus. Additionally transfer the unchanged Portuguese training-only rankers to SROIE OCR for a descriptive cross-language check. These follow-ups are outside H1 and H2.
