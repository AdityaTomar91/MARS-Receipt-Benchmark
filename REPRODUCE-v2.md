# Version 2 replication

Run on a workstation with Python 3.12, in a fresh virtual environment. The reference implementation ran on Windows with CPU inference. Use a dedicated directory for the data. These inputs may contain personal and financial information. Do not use a shared checkout for data or cached predictions.

~~~text
python -m pip install -r requirements-v2.txt
python -m unittest -v
python study2.py ../private-v2 ../results-recomputed
~~~

This command downloads several GB. See inputs-v2.json and fetch.py for the exact sources and checksums. It verifies input artifacts before use. The core commands can also be run separately, in the order specified in study2.py. Timings are platform dependent. Use a new directory if any input, code or environment has changed. The reference run scheduled independent stages concurrently and used the v1 Tesseract cache. The orchestrator runs the same stages serially. For the exploratory transfer comparison, train the choice and tree models once on the original 345 Portuguese training pages and reuse the weights on alternate OCR and English receipts. No English labels are used for fitting. The SROIE-tuned checkpoint must not be evaluated as an independent English holdout on these records.

## What to compare

* Compare parser.json with the parser component of results-v2. The original test includes 219 pages. The alternate OCR panel consists of the first 64 of those IDs in SHA-256 order. An exploratory follow-up runs the identical PP-OCRv4 pipeline on the other 155 pages. The paired change intervals for transfer error resample the same sellers for each stream and recompute the accepted batch, with fitted parameters fixed. Compare transfer.json and transfer-curves.csv for each panel and for the pooled, reranked 219 pages. All engines receive original page pixels, except the explicitly labelled v1 baseline. Detection and recognition may resize internally. EasyOCR uses its Portuguese and English Latin reader. RapidOCR runs the packaged PP-OCRv4 models. There is no human adjudication of OCR-based invoice or receipt cues.
* The public English comparison uses [the 626-page SROIE distribution](https://github.com/zzzDavid/ICDAR-2019-SROIE/tree/27be4271b251c256f695acbade9a801bffe85994). Check its original reuse terms. Images and text boxes stay local. The Portuguese comparison uses [Cruz and Castelli](https://doi.org/10.5281/zenodo.6371710) under CC BY 4.0. This work transforms the annotations and derives aggregate measures.
* Compare cross_validation.json, curves.csv, generation.json and summary.json. Each point is averaged over two out-of-fold rankings. Every qualified page is evaluated exactly once per repeat. Unscorable pages remain in the denominator. AURC is the mean risk over attainable nonempty prefixes. Floor, selection and ranking columns sum to risk. Confidence intervals at individual budgets resample sellers holding predictions fixed. The separate 399-draw contrast refits both primary models and changes the grouped partition. H1 uses a cluster sign test. H2 uses a centered refit bootstrap test. Exact unadjusted page tests are sensitivity analyses. No simultaneous confidence band is claimed.
* For head adaptation the feature vectors come from a frozen LayoutLMv3 encoder. adapt2.py changes the nine output rows of the original classifier by gradient descent. The representative subword maximizes the frozen total score for each amount. A span uses its starting token for alignment. The checkpoint is a community artifact, not an official in-domain training run. It is pinned by revision and digest. The head training labels are weak because equal amounts can occur in different roles.
* The local generative panel uses 16 preselected pages, including failures. SmolVLM has a 512-pixel longest side and image splitting disabled. Donut receives a 640 by 480 image processor target with a CORD total-field prefix. Both use greedy decoding capped at 14 tokens. The geometric mean probability includes the generated stopping token if emitted. This is a descriptive confidence score, not a calibrated probability of correctness.
* The Windows PostgreSQL distribution is unpacked from the pinned Zonky artifact. On other platforms supply a local PostgreSQL 16 installation to pgtrial.py as the first argument and a JSON output path as the second. pgtrial.py uses an isolated directory, random loopback port and one-time account. A process exit leaves committed data in the test cluster. The server is stopped after the experiment, and the test directory is left in the system temp folder for inspection. The script does not connect to a production company. Verify the number of duplicate postings, unresolved records and successful references. Original Tryton results are separate.

## Privacy and audit

Keep scores-local.csv, vectors, all page-level outputs and logs outside the repository. The CSV contains only a local ordinal, repeat, model, score, error and candidate-availability flag. It is pseudonymous and can be linked by a person with access to the source files. The project never uploads it. No participant data were collected. See PILOT.md for the proposed study.

The released worker.json contains only the launcher, package version and aggregate counters from two complete local UiPath runs. The recovery medians refer to two synthetic cases per run. They are smoke-test timings. The UiPath worker retains the v1 sandbox test. If a complete scores-local.csv is present, it also verifies every released risk-curve point against the local page-level decisions. Run the worker against the same data and versions as the release. Local CPU and package differences may produce different results. A mismatch calls for an audit of those differences, never editing the observations to force agreement.

## Separate Odoo control

The optional comparison ran against Odoo Community 18.0-20261223, with no demo data, using a disposable PostgreSQL 16.4 cluster over loopback. The reference source was the [Odoo 18 source archive](https://nightly.odoo.com/18.0/nightly/src/) dated 23 December 2026. The latest link changes. Verify SHA-256 5f0c52a437841d4af54c7777bbc7365c8cb26da543b4c454d3d86e7378281466 before treating a run as an exact replication. Keep third-party source outside the project.

Use a separate Python 3.12 environment containing Odoo, the accounting and US localization modules with their dependencies and both psycopg2 and psycopg. See odoo-versions.txt for the Windows packages used. The reference run used the server and necessary add-ons from the source tree, including automatically installed dependencies and module manifests. The pure Python rjsmin implementation was used. No Odoo software is bundled. Ensure importing odoo succeeds in a new process before running the following command from this repository.

~~~text
python odtrial.py ../private-v2/postgres ../results-recomputed/odoo.json
~~~

The script creates its own test database and credentials, disables HTTP and cron workers and requests no live credentials. It does not install a Windows service. The trial calls account.move through the server API and uses artificial vendor bills. Each serial replay policy gets 12 interrupted drafts and 12 committed postings with an assumed lost acknowledgement. The direct API can behave differently from an interactive form. Count pending records and blocked retries alongside duplicates. The temporary cluster is stopped at the end and remains in the local temporary directory for inspection.
