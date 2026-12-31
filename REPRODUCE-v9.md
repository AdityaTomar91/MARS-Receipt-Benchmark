# Selective receipt extraction with a limited review budget

The [dated plan](PLAN-v9.md) records a retrospective extension. These public benchmarks have been examined before. The timestamp does not constitute independent registration. There was no human study. All model fitting and inference ran locally.

## Quick start

From the checkout with Python 3.12, run the standard-library arithmetic checks without downloads.

~~~text
python check9.py
python explain9.py
~~~

The expected report includes 2,850 evaluation records across three collections, four streams and 20,000 paired group resamples. The two Portuguese pipelines use the same pages. The verifier checks the additive error components, shortlist arithmetic, upper limits on possible corrections, workload counts and area formulas. It cannot reconstruct individual cases from aggregates.

The second command prints the error breakdown for each pipeline and each policy. For SROIE the mass policy starts with 95 errors. The correct amount was absent in 30 and ranked below third in 9.5. The limit of 47 checks leaves at least 8.5 more outside an otherwise perfect queue. The score misses another 30, leaving 17 recoverable errors in the actual queue. These five numbers add to 95. The order of this accounting is fixed. Each figure is a mean across repetitions.

To route a batch of your own probabilities offline, place a JSON array of arrays outside Git. Each row contains the probabilities of distinct candidate amounts in descending order. Their sum can be below one because the model assigns mass to a missing answer. Empty lists are deferred. Do not include text, money, identities or ground truth. Target files must be new and outside the checkout.

~~~text
python queue9.py ../scores.json ../route-mass.json mass
python queue9.py ../scores.json ../route-low.json low
~~~

The output has one action per input row. The program selects up to half of all rows by first score, with original row order breaking ties. Of these it flags one in ten, rounded down, for inspection. The mass policy prioritizes the sum of the next two probabilities. The low policy prioritizes low first scores. The action inspect requests an examination of up to three amounts. The action selected keeps the highest-ranked proposal. The action defer leaves the page outside this batch. No payments, postings, human corrections or writing to a live ledger occur.

## Refit from images

Use 64-bit CPython 3.12.16 on Windows, with the pinned CPU environment. The --no-deps option avoids installing multiple competing OpenCV packages. Choose two separate empty output locations outside the checkout with space for multiple GB of inputs. A complete rebuild of the earlier stages takes hours on CPU.

~~~text
python -m pip install --no-deps -r requirements-v7.txt
python -m unittest discover -v
python reproduce9.py ../private-data ../aggregate-replay
~~~

The driver runs the [v5 pipeline](REPRODUCE-v5.md), including [v4](REPRODUCE-v4.md), then the Japanese mobile recognizer and the new fits, review experiments and checks. See the [v7 protocol](REPRODUCE-v7.md) for the image engine and weights. Only the PP-OCRv5 image input from that protocol is required for the new Japanese ranking. The descriptive v7 engine comparison on the historic split can be rebuilt separately with reproduce7.py. All source files remain under the provider terms.

The recorded v9 run reused validated local OCR and earlier fitted controls. To repeat the new training from those files, use the same command with --verified-cache. This mode requires the v4 Portuguese archives, OCR, old score arrays, the SROIE inputs with seals, and the eight Japanese shards with PP-OCRv5 seals. It refits the choice and tree models. It does not rerun the image engines or historical controls. The new private NPZ files are stored in private9 under the data root. Never add them to Git. Independent reinstallation may change floating-point ties.

## Source and split details

* Cruz and Castelli, [Portuguese company documents](https://doi.org/10.5281/zenodo.6371710), CC BY 4.0. 760 eligible images from 253 seller tax numbers. PP-OCRv4 is the main input. Historical Tesseract also changes resizing and grayscale preprocessing. Use the v4 split generator and score checks. No personal-receipt follow-up is used.
* [SROIE v2](https://huggingface.co/datasets/rth/sroie-2019-v2/tree/ede4bd3cd7e687bd5580d0e3f52cda1b4e9bac1c), release card CC BY 2.0. Pool the two historical shards, remove 15 pixel duplicates and one further ineligible record, then fit on 957 English receipt images in 315 company-name groups. Tesseract reads the images. These estimates are grouped cross-validation on the pooled collection, not the official competition score.
* LLM-jp, [JaWildText](https://huggingface.co/datasets/llm-jp/jawildtext), Apache 2.0. Reuse the v7 image inclusion rules on eight shards. Pool all 1,133 eligible pages, including the earlier training partition, into 1,113 normalized store-name groups. The six cue features remain off. Store names are proxies. The image engine uses [multilingual PP-OCRv5 mobile](https://huggingface.co/nakamura196/ppocrv5-mobile-web-onnx/tree/dc7e2271c00d961a4c0a38dcebe23beb735ba33e).
* The earlier multi-field controls use [CORD v2](https://huggingface.co/datasets/naver-clova-ix/cord-v2), CC BY 4.0. The fixed Portuguese network comparison reuses the [LayoutLMv3 checkpoint](https://huggingface.co/Tanishq71/sroie-layoutlmv3) and predictions described in the v5 guide. Those estimates are separate from v9 cross-validation.

## How to read the aggregate files

Each file reports two repetitions. Their predictions are held out by group. Five outer folds use seeds 2601 and 2602. Each inner three-fold search minimizes mean validation AURC with six settings per model. The two entries per row in folds are zero-based indices into PEN and LEAVES in models4.py. The training procedure never uses test group labels to fit or tune that group's predictor. Equal amounts are collapsed into one candidate.

For each workload in choice and tree, the four values are total errors, the minimum forced by insufficient candidates, extra pages missing the total selected by the ranking, and incorrect choices on pages with an available total. The endpoint end processes every feasible page. AURC is averaged over feasible prefixes. Partial AUGRC uses trapezoids on a coverage axis scaled by the entire evaluation cohort. Cross-engine areas with unequal endpoints must be compared at a common endpoint, as in [the historical matched comparison](results-v4/engine.json).

For the selected half, top1_in and top3_in count exact matches inside the batch. The corresponding out fields count matches among the feasible deferred pages. With k selected pages, h checks and b swaps, the most correct answers attainable by an ideal selector and checker are the minimum of k, top1_in + min(b, top1_out) + h, and top3_in + min(b, top3_out). residual_with_swaps counts remaining errors for b equal to 0%, 1%, 5% or 10% of k rounded down. test_v9.py enumerates every three-state batch through five pages.

The mass and low fields count wrong first answers with the correct value in ranks two or three among the h routed pages. The random field is the expected count for a uniform subset without replacement. The oracle knows the labels and is an upper bound. An ideal check never introduces a new error. This scoring convention measures an opportunity for correction, not an observed correction.

Advantage is the mean paired mass-minus-low count divided by k. Multiply by 100 to obtain potential additional corrections per 100 selected pages. Intervals rerank entire resampled groups at 5,000 draws per pipeline. The two repetitions share each draw. Adjusted intervals divide the two-sided tail probability across the three main collections. The Tesseract control has no adjusted interval. Resamples condition on the fits and do not capture training uncertainty. A draw with no recoverable error in either repetition contributes zero to the comparison.

The [historical interval stress test](results-v5/intervals.json) applies to the older component study. It is not a guarantee for v9 review differences. The UiPath audit worker runs check9.py alongside the earlier result checks and the separate Tryton sandbox tests.
