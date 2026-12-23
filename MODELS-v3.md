# Additional experiments awaiting compute or separate authorization

The main CPU reproduction never sends a document to a model service. These optional experiments do not form part of the CORD test. Do not evaluate a CORD-trained model on the registered test as an independent baseline.

## Full LayoutLMv3 training

After the main run, use `python finetune3.py ../private-v3 ../results-v3` on an approved CUDA workstation. Use the same Python packages with a matching CUDA build of PyTorch. This runner initializes all weights from the pinned community checkpoint in fetch.py. It updates the vision encoder, text encoder and classifier on candidate-level weak targets, using gradient accumulation over eight documents, AdamW, three epochs and two learning rates. The loss groups tied starting tokens by candidate. Conflicting span labels are possible. Each outer test seller is excluded from fitting and from three-way inner selection. Two five-fold repetitions require 70 full training jobs. Per-fold outputs are private. Use an empty directory when changing anything. Only compare at the same coverage with the primary estimates.

## Open vision models

Prestage the model snapshots in a local Hugging Face cache without any document data. The runner requests local files only, with remote code disabled. See MODELS in vision3.py for immutable revisions of Qwen2.5-VL-7B-Instruct and LLaVA-OneVision-Qwen2-7B. Use an approved GPU with bfloat16 support. Run `python vision3.py ../private-v3 ../results-v3 qwen` and repeat with `onevision`. Evaluate all 219 original Portuguese holdout pages in hash order. The much smaller SmolVLM diagnostic uses the original 16 pages and 512-pixel longest edge. Do not compare its workload directly with 219 pages.

The proposal is greedy. Compute the geometric mean generated-token probability including any stop token. For a parseable value, ask a separate question about that exact proposal for an integer confidence from 0 to 100. Generate five stochastic answers with temperature 0.7 and nucleus probability 0.95 and measure the fraction matching the original parsed proposal. Unparseable proposals fail, have no verbal or consistency score, and rank last for those measures. A missing confidence ranks below all numeric scores. Resolve ties by the fixed panel order. Always report missingness, failure counts and exact error at the same half budget.

## Commercial model protocol

No commercial inference was authorized. The comparison is prepared as an offline import only. A future study can use a versioned commercial vision endpoint such as GPT-4.1 with a fixed snapshot chosen before collection. Confirm rights to send the images, retention settings, budget and explicit account approval independently. Record the model ID, date, sampling settings, image resizing, tokenization, returned probabilities, retries and cost before analysis. Use the TASK and JUDGE prompts in vision3.py unchanged and the same panel and sampling schedule. Declare unsupported token scores unavailable.

An authorized investigator can store one JSON file per index from 0000.json to 0218.json under the external private directory generation-commercial. Supply index, answer (string), logprobs (natural-log probabilities of the generated tokens or null), verbal (integer as string or empty), and samples (five answer strings). For malformed greedy answers, use five empty strings and an empty verbal field. Use `python vision3.py ../private-v3 ../results-v3 commercial` to score the complete set offline. This import does not establish that a model was actually run. Retain provenance separately.

## Additional invoices

DocILE requires authorized access from [the dataset maintainers](https://github.com/rossumai/docile). Use `python docile3.py ../docile ../results-v3/docile.json` with an unpacked annotated train/validation distribution containing val.json, annotations and ocr. The script uses the supplied DocTR words on every page of each validation document and a single amount_total label. It excludes absent, ambiguous and unparseable references with counts. No public test labels are inferred. This is a parser transfer test, separate from local PP-OCRv4 recognition. No DocILE outcome is claimed.
