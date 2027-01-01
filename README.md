# CallScribe

Offline call center transcript summarizer for **Hindi, English, and Hinglish** calls.

Given a call transcript, CallScribe generates a structured **English** output with these 5 fields:

1. **Call Summary** (2–3 sentences stating both the customer's issue and the outcome)
2. **Action Taken**
3. **Next Steps** (or `"None"`)
4. **Customer Sentiment**: `Positive`, `Neutral`, or `Negative`
5. **Call Status**: `Resolved`, `Pending`, or `Escalated`

### Call Status Rules

- **Resolved** — fixed during the call
- **Escalated** — handed to another team or senior
- **Pending** — any other open case

## Hard Constraints

- **Budget:** **\$0** (free tiers only; no paid APIs or billing).
- **Model footprint:** Full model folder (weights, tokenizer, and config) strictly **under 100 MB** (`< 100,000,000` bytes).
- **Inference target:** **CPU-only** inference.
- **Offline runtime:** **No network calls** at inference time.
- **Deployment target:** **Streamlit** app on **Streamlit Community Cloud** (free tier: **690 MB–2.7 GB RAM**, 0.078–2 CPU cores, up to 50 GB storage). Keep runtime deployment deps lean (no `torch`/`transformers` at inference time) so the app and `< 100 MB` CTranslate2 `int8` model stay comfortably inside the 690 MB RAM floor.

## How It Works: Model vs Rules

CallScribe runs **100% offline** in [app.py](app.py) (`streamlit run app.py`) and clearly separates **AI-generated notes** from **rule-based checks**:

### From the Fine-Tuned Model (`src/callscribe/inference.py`)
Displayed immediately at the top under **`"AI summary (fine-tuned mT5-small) - verify before saving"`**:
- **5-field English notes** (`Call Summary`, `Action Taken`, `Next Steps`, `Customer Sentiment`, `Call Status`), generated on CPU by our pruned `google/mt5-small` (32,000 tokens) fine-tuned on T4 GPU and quantized with **CTranslate2 (`int8`)** (`78.64 MB`, `< 100,000,000` bytes).
- Stops cleanly after the `Call Status` value; reports real inference latency and model folder size.
- Always uses **beam 4 with no penalties** (`beam4_no_penalty`): beam 4 gave better sentiment, ID and amount accuracy and fewer loops than greedy on validation, at higher latency and slightly lower status accuracy. (`greedy` is kept only in the evaluation scripts and reports.)

### From Deterministic Rules (`src/callscribe/extractive.py` + grounding checks)
Displayed directly below under **`"Check against the call"`** (pure Python stdlib, `< 2 ms`, never paraphrased or translated):
- **Extracted details:** verbatim IDs/references, 10-digit phone numbers, amounts, dates (English + Hindi Devanagari), and timelines.
- **Quoted lines:** exact Customer issue turns and Agent action/promise/timeline turns from English, Hindi (Devanagari), and Hinglish transcripts.
- **Rule-suggested status & sentiment:** keyword hints marked **`"please confirm"`**.
- **Mismatch warnings:** flags any ID, amount, or date in the AI summary not found in the transcript (including alphanumeric IDs like `TKT784521`), any transcript ID missing from the AI summary, status/sentiment disagreements between model and rules, and any within-field repeated-phrase loop.

## v4 Training Recipe

1. **Vocabulary pruning:** `google/mt5-small` pruned from 250,112 → **32,000 tokens** using English/Hindi public frequency (`Helsinki-NLP/opus-100` `en-hi` + Wikipedia samples) blended with SentencePiece scores (`76.8M` params).
2. **Stage 1 (Dialogue Summarization):** Trained `fp32` on [`knkarthick/dialogsum`](https://huggingface.co/datasets/knkarthick/dialogsum) (`2` epochs, `LR=3e-4`, speaker tags normalized `#Person1#:` → `Agent:`, `#Person2#:` → `Customer:`).
3. **Stage 2 (CallScribe 5-field Domain):** Fine-tuned from Stage 1's best checkpoint on **augmented training data only** (`3,995` original + `3,921` consistently augmented = **`7,916` rows** varying ID formats, brands, amounts, dates, timelines, and greetings — zero Gemini calls, zero overlap with `val`, `test`, `regression_calls`, or `handwritten_test`), `fp32`, **lower `LR=2e-4`**, early stopping (`PATIENCE=3`) on problem-level `val.jsonl`.
4. **Export & Verification:** Quantized to **CTranslate2 `int8`** in `models/final/` (`78,636,257` bytes / `78.636 MB`, `< 100,000,000` bytes), `shared_vocabulary.json` rebuilt directly from `spiece.model` and verified by `scripts/check_model_size.py`, tracked via **Git LFS**.

## v4 Evaluation Results (`beam4_no_penalty`, CPU `int8`)

### Validation (`807` rows) & One-Time Synthetic Test (`977` rows)
| Split | Schema OK | Status Acc | Sentiment Acc | ID Exact* | ID Corrupted | Amt Exact* | Date Exact* | Loop (Within-Field) | Hit Max | Latency p50 / p95 (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Val (`807`)** | 100.00% | 98.64% | 90.33% | 82.42% (`751`) | **0 (0.00%)** | 48.57% (`140`) | 96.37% (`441`) | 0.37% (`3`) | 0 | 1105.8 / 1526.3 |
| **Test (`977`, one-time)** | 100.00% | 96.72% | 93.35% | 91.72% (`918`) | **0 (0.00%)** | 51.90% (`210`) | 97.48% (`436`) | 0.10% (`1`) | 0 | 600.7 / 864.7 |

*\*Exact match when present in target (denominator in parentheses).*

- **Per-language test split (`977` rows):**
  - **English (`313`):** status `96.81%`, sent `94.89%`, ID `90.78%` (`0` corrupted), amt `51.52%`, date `96.48%`, loop `0.00%`, p50 `596.9 ms`
  - **Hindi (`263`):** status `96.58%`, sent `90.49%`, ID `91.50%` (`0` corrupted), amt `63.93%`, date `96.33%`, loop `0.00%`, p50 `653.6 ms`
  - **Hinglish (`401`):** status `96.76%`, sent `94.01%`, ID `92.59%` (`0` corrupted), amt `43.37%`, date `98.92%`, loop `0.25%`, p50 `601.2 ms`

### 10-Call Unseen Handwritten Test (`data/handwritten_test/handwritten_10.jsonl`)
- **How they were written:** 10 realistic, hand-written calls (`call01.txt`–`call10.txt`: **6 English, 4 Hindi**) covering unseen real-world scenarios and ID styles (`NSB641908`, `PS23017`, `QC-731905`, `QCR-8821`, `BN-40962`, `MP550218`, `MC-19073`, `MM-77104`, `CR-902144`, `CRB-6018`, `LL-INC-318`, `SB-83019`, `HS-118204`, `HSD-5502`, `TE-660291`, `TE-SR-2044`), converted byte-for-byte verbatim to JSONL with zero text changes. **Never used for training or tuning.**
- **Coverage caveat:** **No unseen Hinglish calls** were included in the 10-call deciding set (the separate 3-call log in `data/regression_calls/regression_3.jsonl` includes 1 Hinglish call, excluded from the v3 vs v4 decision).
- **v3 vs v4 side-by-side (`beam4_no_penalty`, multi-hyphen ID check enabled):**
  - **v3:** `schema_ok = 100%`, `loops = 0`, `corrupted_id_calls = 8/10`, `calls_with_any_warning = 9/10`
  - **v4:** `schema_ok = 100%`, `loops = 0`, **`corrupted_id_calls = 1/10`**, **`calls_with_any_warning = 2/10`**

## Known Limits & Failures

- **Known v4 failures observed on the 10 handwritten calls:**
  - `call10`: dropped `E` in multi-hyphen ID (`T-SR-2044` instead of `TE-SR-2044`; caught by the app's updated ID check) and misstated the issue as `"two additional travel tickets"` instead of a passenger-name spelling error.
  - `call01`: described the unpaid electricity bill as `"unauthorized payment"` and dropped both IDs (`NSB641908`, `PS23017`).
  - `call05`: hallucinated date `9 October` (caught by the app's date check).
  - `call03`: awkward phrasing `"Customer to check the connection and call the customer back tomorrow"`.
- **Omitted rupee amounts:** Stage 1 DialogSum pre-fine-tuning made summaries tighter/shorter, lowering amount exact-match on validation (`48.57%` vs v3 `63.57%`) because optional rupee amounts are sometimes omitted rather than mutated.
- **No unseen Hinglish test in the 10-call set:** Hinglish performance is measured only on the synthetic validation (`99.40%` status, `90.75%` sentiment, `82.79%` ID exact) and test (`96.76%` status, `94.01%` sentiment, `92.59%` ID exact) splits plus the separate 1-call regression check.
- **Rule-based check limits:**
  - Quoted lines are never translated or rewritten from messy ASR text.
  - Requires `Agent:` / `Customer:` turn prefixes for accurate speaker attribution.
  - Rule-based status and sentiment are only suggestions and must always be confirmed by an agent.
  - Unstructured details outside recognized ID, phone, currency, date, and timeline patterns may not appear under extracted details (though they remain intact in the quoted turns).

## Repository Structure

```text
CallScribe/
├── app.py                   # Offline Streamlit app (AI summary first + "Check against the call")
├── configs/                 # Experiment, pruning, training, and export configs
├── data/                    # Small sample data only (large datasets are gitignored)
├── models/
│   └── final/               # Final CTranslate2 int8 model, tokenizer, and config (<100 MB, Git LFS)
├── notebooks/               # Colab & Kaggle T4 fine-tuning and export notebooks
├── scripts/
│   ├── check_model_size.py  # Measures model folder size (<100 MB) and vocab match
│   ├── eval_ct2.py          # CPU CTranslate2 validation evaluator
│   └── generate_data.py     # Resumable free-tier Gemini 3.1 Flash-Lite generator
├── src/
│   └── callscribe/          # Core package
│       ├── __init__.py
│       ├── extractive.py    # Verbatim details, quotes, and rule hints for "Check against the call"
│       ├── inference.py     # Offline CTranslate2 int8 runner + grounding/loop flagger
│       └── schema.py        # Canonical 5-field output schema and status rules
├── tests/                   # Automated tests (incl. 3 hand-typed calls + socket-blocked offline test)
├── .gitattributes           # Git LFS tracking rules for final model weights
├── .gitignore               # Excludes secrets, checkpoints, large datasets, caches
├── .env.example             # Empty GEMINI_API_KEY template (.env is gitignored)
├── requirements.txt         # Lean runtime deps for Streamlit Community Cloud
└── requirements-train.txt   # Data, pruning, training, evaluation, and test deps
```

## Quick Checks

Verify the final model folder stays strictly under 100 MB (decimal `100,000,000` bytes):

```bash
python3 scripts/check_model_size.py models/final
```

Run the offline Streamlit app locally (uses only `models/final/` on CPU, zero network calls):

```bash
streamlit run app.py
```

Run tests:

```bash
pytest -v
```

## Dataset Licenses & Attribution

- **Stage 1 pre-fine-tuning dataset (v4):** [`knkarthick/dialogsum`](https://huggingface.co/datasets/knkarthick/dialogsum) (DialogSum Corpus, Chen et al., 2021).
  - **License:** **CC BY-NC-SA 4.0** (Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International — <https://creativecommons.org/licenses/by-nc-sa/4.0/>).
  - **Restriction:** **Non-commercial use only.** Any model checkpoint or derivative weights trained on DialogSum must carry attribution and share-alike terms, and may **not** be used for commercial purposes.
  - **Modifications:** Dialogue speaker tags (`#Person1#:` / `#Person2#:`) are reformatted as `Agent:` / `Customer:` with the CallScribe prompt prefix for Stage 1 training.
- **Evaluation isolation:** `data/regression_calls/` (3 hand-typed calls, reported separately and never counted in model selection) and `data/handwritten_test/` (reserved for v3 vs v4 evaluation) are **never** used for training, augmentation, or tuning.

## Status

- [x] Step 1: Repository structure, pinned `requirements.txt`, `.gitignore`, `.gitattributes` (Git LFS), `README.md`, and model folder size + vocab gate.
- [x] Step 2: Data pipeline, grounding checks, leak cleanup, problem-level splits, and training-only augmentation.
- [x] Step 3: `google/mt5-small` 32,000-token vocabulary pruning (English/Hindi public frequency + SentencePiece scores).
- [x] Step 4: v4 two-stage `fp32` training (Stage 1: DialogSum `CC BY-NC-SA 4.0` → Stage 2: augmented CallScribe calls).
- [x] Step 5: CTranslate2 `int8` export (`78.64 MB`, `< 100 MB` via Git LFS), offline Streamlit app with `"Check against the call"`, full validation/test/handwritten evaluation, and verified offline fresh clone.
