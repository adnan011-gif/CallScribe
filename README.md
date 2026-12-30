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

## Approach & Current Default View

CallScribe ships **100% offline** with two views in [app.py](app.py):

1. **Default View — Offline Extractive Summary** (`src/callscribe/extractive.py`):
   - **Customer issue:** quotes the customer's main problem turns verbatim (never paraphrased or translated).
   - **Actions and next steps:** quotes agent turns containing actions, findings, promises, or timelines verbatim.
   - **Details:** copies IDs/references, phone numbers, amounts, dates, and timelines directly from the transcript.
   - **Suggested status and sentiment:** rule-based hints marked **"please confirm"**.
   - Supports **English, Hindi (Devanagari), and Hinglish** using zero external model dependencies and `< 2 ms` latency.
2. **Collapsed Section — `"Experimental AI draft - often inaccurate"`** (`src/callscribe/inference.py`):
   - Uses our pruned `google/mt5-small` (32,000 tokens) fine-tuned on T4 GPU and quantized with **CTranslate2 (`int8`)** (`78.64 MB`, `< 100,000,000` bytes).
   - Lazy-loaded on CPU only when explicitly expanded and clicked.
   - Flags any ID, amount, or date not present in the transcript and any within-field repeated-phrase loop.

## Known Limits

- **Why extractive is the default:** The v3 `int8` generative model scores high on unseen-problem status (`98.76%`) and sentiment (`86.49%`), but **hallucinates unfamiliar issues on unseen call types** (e.g., substituting seen training issues instead of rare real-world ones) and shows **ID corruption on Hindi transcripts** (`17/236` = `7.2%` on validation).
- **Extractive view limits:**
  - Quotes exact speaker turns — it does **not** translate Hindi/Hinglish lines into English or rewrite messy ASR text.
  - Requires `Agent:` / `Customer:` turn prefixes for accurate speaker attribution.
  - Rule-based status and sentiment are only suggestions and must always be confirmed by an agent (e.g., subtle sarcasm or implied handover/closure can miss keyword rules).
  - Unstructured numeric/worded details outside recognized ID, phone, currency, date, and timeline patterns may not appear under **Details** (though they stay intact in the quoted turns).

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

## Status

- [x] Step 1: Repository structure, pinned `requirements.txt`, `.gitignore`, `.gitattributes` (Git LFS), `README.md` skeleton, and model folder size gate script.
- [ ] Step 2: Data pipeline and prompt/output formatting.
- [ ] Step 3: `google/mt5-small` vocabulary pruning.
- [ ] Step 4: Fine-tuning on T4 GPU.
- [ ] Step 5: CTranslate2 `int8` export, size verification (`< 100 MB`), and offline CPU inference.
