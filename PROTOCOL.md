# Evaluation plan

This is an exploratory study. This file records the intended comparisons before scoring. It is not a preregistration.

* Use all 813 images from Cruz and Castelli (2022). Require nine digits after stripping punctuation from seller tax ID and a total with zero to two decimal places. Keep no identity or sample-level results in version control.
* Sort unique eligible seller IDs by SHA-256 of the UTF-8 text mars-v1/ followed by the digits. Allocate the first floor(0.5 G) sellers to fitting, through floor(0.7 G) to calibration and the rest to testing. Never fit on the test data.
* Generate candidates from Portuguese Tesseract word output. Compare a fixed cue rule ranked by OCR confidence or rule score, a frozen SROIE LayoutLMv3 transfer baseline, and a conditional choice model with a missing-value class. For the latter, compare acceptance ranked by probability including the missing class, top-two margin and probability after discarding the missing class. Keep the top numeric proposal fixed for these three variants.
* For each method rank test pages and accept the same number at 25%, 50%, 75% and the shared proposal ceiling. Cap infeasible budgets. Report exact-cent errors among accepted proposals and reviews among all eligible pages. Unreadable pages always require review. Use a paired seller bootstrap at 50%, recomputing ranks within each resample. Report uncertainty conditional on the fitted model.
* Independently calibrate 90% split conformal sets using page scores and seller maxima. Report set inclusion, full seller inclusion and singleton numeric decisions. Do not impose a fixed automation rate on conformal sets.
* Separately stress approval checks with simulated current, stale-low, amended-high and missing limits. Count correct proposals blocked and incorrect proposals passed. Do not use simulated orders to train the extractor or to claim genuine order verification.
* Illustrate review and error costs under stated assumptions. Record machine times separately. No human pilot.
* Use forty serial supplier invoices in an ephemeral Tryton company, alternating failure just after saving a draft and just after posting. Check one replay, one conflicting request and the posted move for each case.
