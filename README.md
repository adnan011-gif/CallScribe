# CallScribe

Offline call center transcript summarizer for **Hindi, English, and Hinglish** calls.

Given a call transcript, CallScribe generates a structured **English** output:

1. **Summary** — 2–3 sentences
2. **Issue**
3. **Action taken**
4. **Resolution**
5. **Follow-up**

## Hard Constraints

- **Model footprint:** Full model folder (weights, tokenizer, and config) strictly **under 100 MB** (`< 100,000,000` bytes).
- **Inference target:** **CPU-only** inference.
- **Offline runtime:** **No network calls** at inference time.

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
│   └── check_model_size.py  # Measures model folder size and fails at >= 100 MB
├── src/
│   └── callscribe/          # Core package (inference, formatting, utilities)
├── tests/                   # Automated tests
├── .gitattributes           # Git LFS tracking rules for final model weights
├── .gitignore               # Excludes secrets, checkpoints, large datasets, caches
└── requirements.txt         # Pinned Python dependencies
```

## Quick Checks

Verify the final model folder stays strictly under 100 MB (decimal `100,000,000` bytes):

```bash
python3 scripts/check_model_size.py models/final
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
