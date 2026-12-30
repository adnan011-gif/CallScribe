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

## Planned Approach

1. Base model: `google/mt5-small`
2. Vocabulary pruning (keeping English, Hindi/Devanagari, and Hinglish-relevant tokens)
3. Fine-tuning on a free **T4 GPU**
4. Export & quantize with **CTranslate2 (`int8`)**
5. Store final model weights in `models/final/` using **Git LFS**

## Repository Structure

```text
CallScribe/
├── configs/                 # Experiment, pruning, training, and export configs
├── data/                    # Small sample data only (large datasets are gitignored)
├── models/
│   └── final/               # Final CTranslate2 int8 model, tokenizer, and config (<100 MB, Git LFS)
├── notebooks/               # T4 GPU fine-tuning and export notebooks
├── scripts/
│   ├── check_model_size.py  # Measures model folder size and fails at >= 100 MB
│   └── generate_data.py     # Resumable free-tier Gemini 3.1 Flash-Lite generator
├── src/
│   └── callscribe/          # Core package (output schema, inference, utilities)
│       ├── __init__.py
│       └── schema.py        # Canonical 5-field output schema and status rules
├── tests/                   # Automated tests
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
