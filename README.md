# MARS Receipt Benchmark

## Version 9 · Selective extraction under a review budget

Where do receipt errors arise, and which ones could a three-amount shortlist resolve? This release extends the v4 extraction study with nested grouped evaluation on 2,850 Portuguese, English and Japanese images. It includes the earlier network, multi-field and uncertainty controls as separate experiments. The earlier releases remain available below.

**Start here** · [Study plan](PLAN-v9.md) · [Reproduction guide](REPRODUCE-v9.md) · [Aggregate results](results-v9/) · [Offline review queue](queue9.py)

Run `python check9.py` without data or extra packages. Run `python explain9.py` to see where the errors occurred and which ones each queue reached. The UiPath audit now checks v9 automatically. All individual scores, source images, group records and manuscript files remain outside the public release.

| Image pipeline | Eligible pages | Selected pages | Mean first-choice errors | Mean recoverable by inspecting all top-three lists | Mean flagged with the alternative score | Mean flagged by low confidence |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Portugal, PP-OCRv4 | 760 | 380 | 6 | 3 | 0 | 0.5 |
| SROIE, English Tesseract | 957 | 478 | 95 | 55.5 | 17 | 15 |
| JaWildText, PP-OCRv5 | 1,133 | 566 | 15.5 | 10.5 | 2.5 | 1 |
| Portugal, historical Tesseract | 760 | 380 | 115 | 45.5 | 12 | 3 |

Rows average two five-fold repetitions. Each routing policy flags at most one in ten selected pages. A flagged error counts only when the correct total is the second or third suggestion. The first three paired intervals all include zero. The historical contrast used a different preprocessing pipeline and is exploratory. No human accuracy or cost reduction was measured. The same Portuguese pages appear twice. These datasets were previously studied, and the dated GitHub plan has no independent registration.

## Version 7 · Whose error is controlled?

See the [dated study plan](PLAN-v7.md), [historical follow-up plan](PLAN-v7-historical.md), [reproduction guide](REPRODUCE-v7.md) and [aggregate results](results-v7/). Run `python check7.py` offline to check the summaries. Both plans were posted on GitHub without independent registration.

On 651 held-out retail customers, the monitored mixture covered 63.65% of work with 6.83% error. An exact test using one calibration invoice per customer covered 69.91% with 8.42% error. Both checks were below 10%. The planned comparison therefore favored the exact test for coverage. A separate analysis found that weighting invoices and customers differently could reverse the decision at a fixed cutoff. An earlier cohort of 1,508 disjoint customers did not confirm the discrepancy.

The power study resamples intact groups at six sizes and asks how often a rule serves at least 35% of work within its risk budget. At a 1% digit error target, the monitored and exact procedures averaged 84.88% and 60.64% coverage across repeated allocations. In a paired image comparison, PP-OCRv5 recovered the annotated amount among candidates for 984 of 990 Japanese receipts and Tesseract for 711. Store names are proxy groups. The release includes no source records, identifiers or individual scores.

## Version 6 · Repeated observations in selective extraction

Read the [dated plan](PLAN-v6.md), [reproduction guide](REPRODUCE-v6.md) and [aggregate results](results-v6/). Run `python check6.py` to check the public summaries offline. The GitHub plan is a public timestamp without independent registration.

The primary study uses Portuguese seller tax identifiers. At a 10% target, mean coverage over 1,000 paired allocations was 34.98% with adaptive betting and 34.87% with one exact draw. The terminal mixture covered 47.21%. These repeated allocations reuse 127 sellers. They measure sensitivity to allocation.

The estimated error correlation among 59 sellers with repeated feasible pages was 0.291. In a simulation at this correlation with 400 groups, splitting each group into four identifiers increased unsafe adaptive issuance from 0.69% to 11.03%. Those are simulation frequencies. Held-out risk exceedances on the public benchmarks answer a different question.

The Japanese image analysis found the correct candidate on 711 of 990 evaluation pages, compared with 989 using the supplied transcripts under the same cue restrictions. Store names are proxies. Only 22 groups reached the first OCR cutoff, so both primary tests abstained at 10%. A separate NIST task evaluates repeated handwritten digits grouped by writer. It is independent of the receipt analysis.

Of 3,580 writer groups, 1,432 were reserved for fitting. On the other 2,148 writers the adaptive and exact procedures both reached 100% mean coverage at a 10% target. At 5% their mean coverages were 100% and 99.78%. A separate 60-page Portuguese SmolVLM comparison gave 14 correct selections with ascending options, seven with reversed options and 13 with a blank image. See [the control counts](results-v6/vision.json) before attributing performance to image content.

The public release contains code, instructions and summaries. Source records, model weights and individual predictions remain outside the repository. Earlier studies below retain their original labels and settings.

## Version 5 · Seller-level risk control for receipt extraction

The [dated plan](PLAN-v5.md) sets out the Japanese check. The [reproduction guide](REPRODUCE-v5.md) covers access terms, CPU commands and assumptions. Run `python check5.py` for a local check of the [aggregate results](results-v5/).

On 340 held-out Japanese store-name groups, the planned 10% rule accepted 316 of 353 receipts with 19 errors. Equal-group coverage was 89.66% and conditional error was 6.07%. The input was transcribed text with geometry. The Portuguese OCR rule accepted 29 of 60 pages with one error. In-domain SROIE and CORD abstained at this target. CORD groups are approximate layout bins.

In a four-copy simulation at a 5% target, an adaptive test monitored over sellers first reached 80% power at 425 sellers. Monitoring the original fixed mixture reached it at 375. One page per seller needed 300. Treating correlated copies as independent inflated false certificates. These counts depend on the simulated distribution.

Additional results cover the coverage ceiling, full-network CPU fine-tuning, a prompted Donut baseline, field-level choices and interval calibration. The release contains code and aggregates. Earlier releases below document the research history.

## Version 4 · Selective extraction of receipt totals

How many mistakes are forced by the requested workload? If a candidate list contains the correct amount on G pages, any list-based system accepting k pages must make at least max(0, k − G) errors. The study separates that lower bound from avoidable page selection and wrong choices among available amounts. A separate calibration experiment weights sellers equally before conditioning on acceptance.

Read the [reproduction guide](REPRODUCE-v4.md) or run `python check4.py` for an offline check of the [released aggregates](results-v4/). The end-to-end command in the guide runs locally on a CPU. Individual scores, OCR text and source documents are excluded from this repository.

| Question | Observed result | Evidence |
| --- | --- | --- |
| What happened at half coverage? | Across two Portuguese five-fold repetitions, PP-OCRv4 choice averaged six errors per 380 decisions. The floor was zero, two selected pages lacked the target and four choices were wrong. | [Risk components](results-v4/paddle-estimates.json) |
| Can rankings change with workload? | Six of 45 PP-OCRv4 policy pairs reversed between half risk and AURC. The choice versus learned-terms reversal recurred in 45.35% of paired seller resamples. | [Paired contrasts](results-v4/paddle-estimates.json) and [Holm adjustment](results-v4/holm.json) |
| Did the seller test support a cutoff? | In the primary Portuguese split the 10% target accepted 29 of 60 held-out pages with one error. Seller-weighted coverage was 48.59%. The 5% test abstained. Neither external primary split gave a certificate. | [Seller tests](results-v4/seller.json) and [power](results-v4/power.json) |
| Did the model transfer? | On the reserved SROIE split, the fixed Portuguese model made 40 errors in 173 decisions. After excluding the seven images shared with the training split, it made 39 in 170. | [Local specification](sroie4.py) and [English transfer](results-v4/sroie.json) |
| Was the value at the total location? | On 95 eligible CORD test images, PP-OCRv4 localized 82 totals, the Tesseract union 51, PP-OCRv5 Mobile 86 and EasyOCR 53. A separate diagnostic used supplied words on all 1,000 records with 966 eligible totals. | [Image experiment](results-v4/cord-localization.json) and [supplied words](results-v4/cord-transcribed.json) |

The Portuguese results and added CORD comparisons are exploratory. The [original CORD plan](PLAN-v3.md) and local SROIE specification have no independent registration. Several [simulated interval coverages](results-v4/simulation.json) fell below the nominal 95%. The risk test assumes independent sellers and a fixed predictor. Performance on small check sets varies substantially.

The [UiPath replay](results-v4/worker.json) checked 30,400 local score records, rebuilt 14,590 ranking prefixes and ran two Tryton sandbox cases. Operational recovery remains a separate study.

## Version 3 · Historical results

The original two-engine comparison used a [dated CORD protocol](PLAN-v3.md). The fixed parser found the annotated total on 90 of 95 eligible test receipts with PP-OCRv4 and 43 with English Tesseract. Five of 100 receipts lacked the specified reference. The +49.5 percentage point difference met the ten-point margin. This measures presence anywhere in a list. Selecting the correct amount is a separate task.

All other analyses are exploratory. On 760 Portuguese pages PP-OCRv4 supplied 695 totals and the older Tesseract pipeline supplied 429. At 380 decisions the choice model averaged seven and 116 errors, respectively, over two seller-disjoint five-fold repetitions. No threshold passed the [seller-level selective error test](results-v3/ltt.json) in Portugal, SROIE or Japan. Abstaining throughout leaves the conditional error undefined. The small generative panel produced no correct answers.

See the [reproduction guide](REPRODUCE-v3.md), [aggregate results](results-v3/), [independent audit protocol](AUDIT-v3.md) and [unrun model protocols](MODELS-v3.md). Run `python check_public3.py` without training or downloading documents to check the released arithmetic. Individual scores and annotation materials stay outside this repository. [UiPath Robot](results-v3/worker.json) replayed 24,320 private decisions against 11,672 aggregate prefixes and checked two local Tryton invoices.

The process-management experiment is separate. [Synchronized PostgreSQL clients](race3.py) test duplicate delivery, changed amounts and reference reuse across companies. In 250 two-company pairs, a global reference key suppressed 250 of 500 legitimate rows. A company-scoped key preserved all 500 under this identity contract. The fixtures are synthetic.

## Version 2

Use [the v2 reproduction guide](REPRODUCE-v2.md), [analysis plan](PLAN-v2.md), [aggregate curves and results](results-v2/) and [persistent database controls](postgres.json) for the revised study. The pilot in [PILOT.md](PILOT.md) is proposed only. All v1 data below are retained for traceability. The filename proxy and simulated gold-relative limits have been retired as evidence.

The decomposition separates the minimum error forced by the candidate lists, excess selection of pages without the correct value, and wrong choices when it is available. It applies to every attainable workload. On 760 documents in two five-fold partitions, mean risk at 50% coverage was 29.9% for LightGBM and 30.5% for the conditional choice model. A paired bootstrap with refitting did not resolve this small difference. The 2,000-case PostgreSQL control measures serial and concurrent replay in a local test database. It is separate from the Tryton ERP experiments.

In a separate exploratory comparison, PP-OCRv4 supplied the correct value for 188 of 219 test pages, compared with 116 using the original Tesseract pipeline. Both used the expanded parser. On the 155 follow-up pages, the same choice model made 4 errors with PP-OCRv4 and 26 with Tesseract at a budget of 77 automatic decisions. The comparison includes all pages in the denominator. The accepted subsets can differ. See [transfer results](results-v2/transfer.json).

[UiPath Robot](uipath/) ran the offline worker against cached decisions and two Tryton test invoices. Its [aggregate report](results-v2/worker.json) covers all 5,600 main curve points. Other ERP and database experiments ran separately.

The [Odoo Community control](results-v2/odoo.json) used test bills on a separate PostgreSQL server. Blind replay after an assumed lost acknowledgement made 12 extra postings. Lookup completed all 24 interrupted requests once. In the [Tryton control](results-v2/tryton.json), similarity warnings stopped all 36 blind retries. The two controls use different ERP interfaces and interruption schedules.

## Version 1

A reproducible audit of invoice and receipt total extraction, referral for manual review and serial retry handling. This repository contains code and aggregate counts only. It never posts extracted values to a live company.

## What the experiment measures

The source is [Cruz and Castelli (2022), Zenodo 6371710](https://doi.org/10.5281/zenodo.6371710), licensed [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). This study normalizes annotations, derives OCR features and reports aggregate outcomes. Of 813 Portuguese invoices and receipts, 760 meet the total and seller-ID rules. There are 345 training, 196 calibration and 219 test documents from disjoint sets of 126, 51 and 76 recorded sellers. All pages, including those with no recognized candidate, count toward the workload.

At the 109-page budget the OCR-confidence selector made 51 errors, a cue score made 52, a [frozen SROIE LayoutLMv3 checkpoint](https://huggingface.co/Tanishq71/sroie-layoutlmv3/tree/b7ddbc53b26884e32a803d7fc52525894e67102c) made 41 and the locally fitted model made 42. All methods share Portuguese [Tesseract](https://github.com/tesseract-ocr/tessdata_fast) candidates. The annotated value was present for only 111 of 219 test pages. The transfer model was trained elsewhere and has a different training budget. The seller bootstrap does not establish superiority. No method here is approved for unattended financial posting.

See [the protocol](PROTOCOL.md), [document outcomes](results.json) and [Tryton results](erp.json). The comparison at the observed conformal workloads and the previous-file sensitivity analysis were added after the first scores and are exploratory. File order does not establish purchase order or time. The previous-file proxy is independent of the current annotation but may be related through seller. The separate gold-relative limits deliberately illustrate circular checks. Neither series uses real purchase orders.

## Reproduce locally

Use 64-bit Python 3.12 in a clean environment. The recorded run used Windows, Tesseract 5.5.4 and CPU inference. Tesseract development libraries and trained data may need separate installation on systems without tesserocr wheels. Keep the data directory private, separate from this checkout, and use a fresh directory when changing versions or settings. The archives contain personal and financial data. Fetching downloads about 920 MB, with additional disk space required for dependencies. Do not upload raw files, OCR caches or pilot logs.

~~~text
python -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements.txt
python -m unittest -v
python fetch.py ../mars-private
python ocr.py ../mars-private --workers 2
python layout.py ../mars-private --threads 3
python evaluate.py ../mars-private ../mars-private/recomputed.json
python erp.py ../mars-private/erp.json
~~~

On Unix use the environment's bin/activate script. The fetcher verifies SHA-256 hashes before use. The OCR and model stages skip cached pages. The model loads safetensors locally, uses the checkpoint tokenizer, resizes to 224 square pixels and converts historical LayerNorm parameter names before strict loading. Exact floats, runtime and OCR results can depend on the platform. For deterministic comparisons inspect counts first. No random initialization determines the fitted weights.

## Interpreting the files

* matched groups are requested percentages rounded down and capped at the number of pages with amount candidates. Errors count incorrect exact-cent numeric proposals. Full denotes the numeric proposal ranked with the outside option present. Observed renormalizes over numeric candidates alone. Margin subtracts the strongest alternative including the outside option. The rule and OCR selectors choose the same candidate and differ in ranking.
* In split conformal evaluation the missing class is the target if OCR missed the total. Covered counts include that class. Only singleton numeric sets qualify for acceptance. Scores are calibrated without using test labels. The matched budgets use retrospective batch sorting and require no test-label threshold.
* bootstrap contains 2,000 paired, seller-resampled percentile intervals at the half budget. Differences subtract the named method from full. The fitted parameters stay fixed.
* timings_s.seconds measures the OCR call after resizing. timings_s.latency measures tokenization, preprocessing and model inference after image decoding. Timings are machine measurements with no interpretation as human labor.
* scenarios assumes a review duration, wage, penalty per error and residual review error probability. Units are illustrative. Neither these costs nor human accuracy were measured.
* erp.py uses the Tryton supplier-invoice module, Proteus and an in-memory SQLite test company. A serial reference lookup and amount check handle retries within a fixed supplier, currency and expense account. A draft or posted response is interrupted, then retried, replayed and challenged with a one-cent change. The wrapper performs duplicate detection. No concurrency, validated-only interruption, outage, restart durability or atomic exactly-once guarantee is tested. Never use the test setup on a configured ERP service.

## UiPath

Open uipath/project.json in UiPath Studio for Windows with System Activities 25.10.0. Supply three trusted absolute string paths as workflow inputs. Set in_PythonExe to the environment's Python executable, in_Repo to this folder containing robot.py, and in_Data to the external directory. Use a dedicated empty directory for a two-case sandbox smoke test. With both complete caches present the workflow also recomputes aggregate results. It returns out_Report, the path to robot-audit.json. The package is a local audit runner. The 40-case experiment is run separately with erp.py.

## Optional human study

After obtaining appropriate permission and consent, run python review.py ../mars-private --count 20 with a Tk-enabled Python. The reviewer enters the total without seeing the label or suggestions. The first run creates pilot.csv exclusively. It records elapsed seconds, exact agreement and absolute discrepancy in cents by trial. This measures blind transcription in a resized view. It cannot establish downstream correction expense. The public results contain no pilot observations.
