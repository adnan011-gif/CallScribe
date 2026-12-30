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

### From Deterministic Rules (`src/callscribe/extractive.py` + grounding checks)
Displayed directly below under **`"Check against the call"`** (pure Python stdlib, `< 2 ms`, never paraphrased or translated):
- **Extracted details:** verbatim IDs/references, 10-digit phone numbers, amounts, dates (English + Hindi Devanagari), and timelines.
- **Quoted lines:** exact Customer issue turns and Agent action/promise/timeline turns from English, Hindi (Devanagari), and Hinglish transcripts.
- **Rule-suggested status & sentiment:** keyword hints marked **`"please confirm"`**.
- **Mismatch warnings:** flags any ID, amount, or date in the AI summary not found in the transcript (including alphanumeric IDs like `TKT784521`), any transcript ID missing from the AI summary, status/sentiment disagreements between model and rules, and any within-field repeated-phrase loop.

## Known Limits

- **Fine-tuned model limits:** The v3 `int8` model scores high on unseen-problem status (`98.76%`) and sentiment (`86.49%`) on the validation split, but **hallucinates unfamiliar issues and IDs on unseen real-world calls** (e.g., substituting `ORD SK789456` / `13 June` or `TKT784521` instead of `TXN784521`) and shows **Hindi ID corruption** (`17/236` = `7.2%` on validation). Always verify against `"Check against the call"` before saving.
- **Rule-based check limits:**
  - Quoted lines are never translated or rewritten from messy ASR text.
  - Requires `Agent:` / `Customer:` turn prefixes for accurate speaker attribution.
  - Rule-based status and sentiment are only suggestions and must always be confirmed by an agent.
  - Unstructured numeric/worded details outside recognized ID, phone, currency, date, and timeline patterns may not appear under extracted details (though they remain intact in the quoted turns).

## Repository Structure

```text
CallScribe/
├── app.py                   # Offline Streamlit app (extractive default + collapsed AI draft)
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
│       ├── extractive.py    # Zero-hallucination verbatim extractive summarizer (EN/HI/Hinglish)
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

- [x] Step 1: Repository structure, pinned `requirements.txt`, `.gitignore`, `.gitattributes` (Git LFS), `README.md` skeleton, and model folder size gate script.
- [ ] Step 2: Data pipeline and prompt/output formatting.
- [ ] Step 3: `google/mt5-small` vocabulary pruning.
- [ ] Step 4: Fine-tuning on T4 GPU.
- [ ] Step 5: CTranslate2 `int8` export, size verification (`< 100 MB`), and offline CPU inference.
