# Independent annotation protocol

**Status** — human work pending. The software produces unrated records only. Two readers cannot be replaced with two runs of a model. Obtain the required permissions for local viewing and human participation before distributing materials.

## Sampling and access

Run `python audit3.py ../private-v3` after both Portuguese OCR caches are complete. The frame is the 760 eligible Portuguese pages. Select up to 120 distinct PP-OCRv4 misses by seed 177. If fewer than 120 exist, supplement with Tesseract misses on different pages where PP-OCRv4 found the reference. Report results by source. The latter stratum cannot estimate the overall Tesseract miss distribution. No inference about the full population of invoices follows from a miss sample.

The local audit-v3 folder has an investigator-only key, an evidence directory and separate A and B rating files. Each reader needs a separate access-controlled copy of the evidence and their own blank file. Never send the key, other ratings, participant information or original filenames. The runner does not implement access control. Agree a deletion date and withdrawal procedure in advance. Use separate training cases and freeze the coding manual before the study.

## What to inspect

Read the numbered image first. Identify its type from the visible document structure and wording, then transcribe the transaction total. Only then inspect the corresponding JSON containing the reference and candidate amounts in hundredths, OCR words, normalized bounding boxes, recognizer confidences and line numbers. If the reference conflicts with the print, do not silently fix it. Record one primary cause under this priority order.

1. **label_mismatch** — a clearly legible amount due disagrees with the supplied annotation.
2. **unrelated_field** — the plausible target is a different semantic field, such as cash tendered, tax, change or previous balance. Prefer this code over label_mismatch if that alternative role is visible.
3. **ocr_miss** — the annotated amount is visible but the recognizer lost or changed a necessary character.
4. **split_token** — all characters are present in the correct sequence but segmentation, line boundaries or the gap rule prevent reconstruction.
5. **parser_rule** — an intact recognizable expression is rejected by normalization or syntax.
6. **indeterminate** — evidence is ambiguous, unreadable or insufficient. Do not guess.

Type choices are invoice, receipt, mixed, other and indeterminate. An invoice requests or records a billed amount with invoice identifiers and billing parties. A receipt documents a completed sale with tender or payment evidence. Use mixed when both roles are visible. A keyword alone is insufficient.

## Analysis and adjudication

Lock both original files and run `python audit3.py ../private-v3 --compare`. The script rejects empty labels, missing cases, duplicates and mismatched reader IDs. Record raw agreement, confusion counts and unweighted Cohen kappa separately for cause and type. Kappa is undefined if expected agreement is one. Never discard uncertain cases to increase agreement. Resolve disagreements through documented review of the page, retain both original ratings, fill only unresolved adjudication fields and rerun the command. Tabulate causes by adjudicated type. Agreement within a consensus-defined type is descriptive. Use adjudicated type labels for these pages only. Classifying the full corpus requires a separate complete type audit.

The optional timed correction pilot is a different experiment. See PILOT.md. Do not use annotation time, model latency or database timings as reviewer time.
