# Reproducing the v3 studies

## Inspect the release offline

Run `python check_public3.py` from the repository in Python 3.12. It requires only the standard library. It recomputes point estimates from the public curves, checks the decomposition, paired area differences, CORD margin, selective tests, generative sums and concurrency accounting. It cannot recover document scores or resampling uncertainty from aggregates alone.

## Recompute from source

The reference system used 64-bit Windows, CPython 3.12.16 and CPU inference. Use a clean environment. Install `python -m pip install --no-deps -r requirements-v3.txt` in that environment. The list pins the Windows CPU runtime and uses one headless OpenCV wheel to supply cv2. RapidOCR's package metadata names the GUI wheel. Installing both writes overlapping modules. The optional EasyOCR experiment from v2 has a different environment. Test the installation with `python -m unittest discover -v`.

Use two empty directories outside Git. The following single command runs the document experiment and the isolated PostgreSQL and Tryton controls.

~~~text
python reproduce3.py ../private-v3 ../recomputed-v3 --systems
~~~

Omit the systems flag to reproduce only the document experiments. Expect several GB of downloads and hours of CPU work. Input retrieval requires network access to the public archives. Inference runs locally. No document, score or prompt is sent to an inference service. Check data terms before retrieving materials. Avoid cloud-synced storage for private inputs. The reference run reused verified caches, split independent recognition and refitting jobs across workers and ran the stages separately. The serial entry point invokes those stages in order. It has no UI, Docker or commercial API dependency. It does not recreate the original time order of the prospective test.

When resuming, use exactly the same input hashes, versions, code and options. A changed experiment needs new directories. The cache does not identify a model edit. For a clean comparison use an empty workspace. If evaluating approved files on another operating system, supply PostgreSQL 16 under private-v3/postgres with executables in bin. PostgreSQL controls create fresh clusters on loopback with random credentials. Temporary clusters remain in the local temp directory after shutdown. They do not accept a production connection string.

## Source material and scope

* The [Portuguese corpus](https://doi.org/10.5281/zenodo.6371710) by Cruz and Castelli is used under CC BY 4.0. We normalize labels, group sellers and report derived statistics. The hashes and the pinned SROIE LayoutLMv3 classifier are in fetch.py.
* The [SROIE distribution](https://github.com/zzzDavid/ICDAR-2019-SROIE/tree/27be4271b251c256f695acbade9a801bffe85994), English language data and the small SmolVLM checkpoint are specified in inputs-v2.json. The English count from v2 is reproduced with external2.py. English transfer uses the Portuguese choice model. The SROIE-trained classifier is excluded there.
* [CORD v2](https://huggingface.co/datasets/naver-clova-ix/cord-v2) uses the official test split only. The [prior plan](https://github.com/AdityaTomar91/MARS-Receipt-Benchmark/blob/e904b47488b62a5b48ace8e4a51ed4b7424c14df/PLAN-v3.md) was committed before retrieval. external3.py predicts from the image column and checksums the cache before reading labels. A local checksum detects changes against that seal. It cannot independently prove what anyone knew. Prior model exposure to this public dataset is unknown.
* [JaWildText](https://huggingface.co/datasets/llm-jp/jawildtext) uses only the first receipt KIE training shard. inputs3.py pins both Parquet sources and checksums. Recognition on Japanese pages is a transfer diagnostic. After seeing the primary parser fail on Japanese receipts, japan_parser3.py tests currency normalization and embedded numeric spans. Those expansions can only enlarge the original lists. They do not affect the CORD or seller results.
* RapidOCR supplies the PP-OCRv4 models. modern3.py pins the [PP-OCRv5 Mobile ONNX conversion](https://huggingface.co/nakamura196/ppocrv5-mobile-web-onnx) and checks the Latin dictionary. Modern transfer is limited to the original 64-page panel. extras3.py fits on the earlier 345 PP-OCRv4 pages then scores all three held-out streams at a common 32-page budget.

## Statistical checks

1. The Portuguese cohort contains 760 pages and 253 seller groups. Two shuffled five-fold partitions use seeds 2601 and 2602. Learned families each choose between two settings by three inner group folds on validation AURC. The cue, OCR and frozen policies are fixed. The margin and numeric-only scores share the choice fit. The conformal results reuse the earlier fixed design separately. In the choices arrays, 0 and 1 index GRID in study3.py.
2. The two public curve files contain one row per attainable prefix per policy, averaging across repetitions. Coverage includes all pages in its denominator. Risk, floor, selection and choice are fractions of accepted cases. Generalized risk divides cumulative error by all pages. AURC averages attainable risks. Partial AUGRC uses the area of the linearly interpolated generalized risk including the origin. The cross-engine contrast always uses the shorter ranking in each draw.
3. Each estimate triple gives the point, 2.5th and 97.5th percentiles in fractional units. Differences use the named order. Resample entire sellers 2,000 times on the same indices across policies. Recalculate rankings and budgets. The main intervals hold fitted scores fixed. The 1,000-draw refit sensitivity uses the first-grid choice and tree settings and a new grouped partition per draw. It does not include new tuning. An optional longer sensitivity is `python refit3.py ../private-v3 ../recomputed-v3 1000 0 1 --retune`. It is outside the reported run.
4. risk3.py tests a 10% conditional error target with the fixed order in CUTS using one sampled page per identified seller. It stops on the first failed test. Empty acceptance has undefined error. The guarantee assumes independent, identically distributed seller units and a fixed model and sequence. Grouping store names across languages is approximate. The results are exploratory, with no familywise claim across datasets.
5. The generation files separate unsupported answers from wrong ones. An unavailable confidence signal has no curve. Intervals in areas-smol.json are especially fragile on this small panel. See MODELS-v3.md for pending comparisons. The audit tool creates blank packets only. See AUDIT-v3.md for reader procedures.
6. The private scores-v3.csv has a stable ordinal, OCR engine, method, repeat, confidence, error and availability. A blank score and error mean no proposal. `python verify3.py ../private-v3 ../recomputed-v3` checks the private rows against every public prefix and both area totals. Never add this CSV, per-case caches, seals, images, audit packets or reviewer files to Git.

## Language sensitivity

The Portuguese total comes from the source annotations. No manual translation or independently validated semantic labels are assumed. The post hoc language3.py diagnostic disables feature columns 6 through 11 inclusive and retrains the choice model within the original nested partitions. It retains the numeric parser and its currency syntax. The observed increase from 7 to 23 errors per 380 accepted pages measures six features together. The identity of accepted pages can differ between rankings. See results-v3/language.json.

## Process experiments

race3.py forces two empty scoped reads before either insert, then records inserted, reconciled, conflict and scope-collision outcomes. Requests with distinct companies are independent by construction. The outputs count records, not payments. Compare results-v3/race.json. The optional systems run also recreates postgres.json and results-v2/tryton.json. The previous Odoo environment and UiPath launcher require separate applications. See the [v2 guide](REPRODUCE-v2.md) and [workflow](uipath/). These integration checks are separate from the concurrency run. The local UiPath worker checks v3 curves when the private score table is present.
