<h1 align="center">Transformer Observability &amp; Serving Lab</h1>

<p align="center">
  A white-box inference and CPU serving workbench built around <code>chinna_BERT</code>, a ~628k-parameter Transformer encoder trained from scratch in PyTorch.
</p>

<p align="center">
  <img src="docs/images/inspect-positive.jpg" alt="Transformer Observability & Serving Lab live inspection view" width="840" />
</p>

<p align="center">
  <a href="https://transformer-observability-and-serving-lab.onrender.com/"><strong>Open Live Lab</strong></a> ·
  <a href="https://transformer-observability-and-serving-lab.onrender.com/docs">API Docs</a> ·
  <a href="docs/notes.md">Engineering Notes</a> ·
  <a href="notebooks/bert_scratch.ipynb">Training Notebook</a>
</p>

<p align="center">
  <img src="https://github.com/abhinotnow/sentiment-analysis-using-transformers/actions/workflows/ci.yml/badge.svg" alt="CI" />
</p>

---

## Why I built this

After finishing Andrej Karpathy's *Zero to Hero* series, I built a small bidirectional Transformer encoder (`chinna_BERT`, ~628k parameters) from scratch in PyTorch and trained it on IMDB movie reviews. Like most student ML repos, it originally stopped at a notebook, a loss curve, and a basic `/predict` route.

That leaves out the engineering questions that actually matter when you serve a model in production:

1. **What is the model doing inside?** Exposing per-head attention matrices `(2 × 4 × T × T)` and proving structural invariants (padding-mask invariance, row-sum normalization, determinism) in CI.
2. **Where does time go on CPU?** Measuring tokenization, forward pass, and output shaping separately as sequence length grows from `T=16` to `T=256`.
3. **What actually happens when you optimize it for serving?** Freezing the exact same weights and comparing **PyTorch eager FP32**, **ONNX Runtime FP32**, and **ONNX Runtime dynamic INT8** on `p50`/`p95` latency, disk size, and numerical drift, including where quantization makes short sequences *slower*.

> The original sentiment-analysis app (with DistilBERT & TF-IDF baselines) is preserved under the `legacy-sentiment-app` git tag.

---

## What you can try live

Open the **[Live Lab](https://transformer-observability-and-serving-lab.onrender.com/)** *(free Render instance; may take ~30s to wake on first load)* or hit the **[Swagger API docs](https://transformer-observability-and-serving-lab.onrender.com/docs)**:

- **Inspect (`POST /inspect`):** Paste any short review, switch between `PyTorch`, `ONNX FP32`, and `ONNX INT8` in one click, hover any token to see what it attends to, and compare all 8 attention heads on a shared `vs 1/T` diverging scale.
- **Benchmark (`POST /benchmark`):** View the Apple Silicon baseline chart and trigger a bounded live CPU sweep directly against the hosted container.

| All 8 Attention Heads (`vs 1/T` diverging scale) | Single-Head Attention (hover readout &amp; scaled weights) |
| :---: | :---: |
| ![All 8 attention heads on a shared diverging scale showing head specialization](docs/images/attention-all-heads.jpg) | ![Single-head attention matrix with hover readout and dynamic scaling](docs/images/attention-single.jpg) |

---

## What the benchmarks showed

| Metric | Result | Context |
| :--- | :--- | :--- |
| **ONNX FP32 speedup** | **11.3×** at `T=16` (`2.7×` at `T=256`) | `2.056 → 0.182 ms` p50, **`0.000000`** max logit drift |
| **INT8 artifact size** | **0.665 MB** (`3.64×` smaller) | Down from `2.420 MB` FP32 via `quantize_dynamic` |
| **Verification** | **36/36 pytest** + `ruff` + `docker build` | Runs on every push in GitHub Actions CI |
| **Container size** | **281 MB** compressed | Multi-stage, non-root, Linux CPU-only PyTorch |
| **Model accuracy** | **84.59%** (10k IMDB test split) | From scratch, no pretraining (`628,226` params) |

```mermaid
xychart-beta
    title "CPU p50 Latency by Sequence Length (ms, Apple Silicon ARM, batch=1, 100 runs)"
    x-axis "Sequence Length (tokens)" [16, 32, 64, 128, 256]
    y-axis "p50 Latency (ms)" 0 --> 4.2
    line "pytorch" [2.056, 2.033, 2.100, 2.391, 3.902]
    line "onnx_fp32" [0.182, 0.278, 0.456, 0.822, 1.426]
    line "onnx_int8" [0.192, 0.245, 0.363, 0.697, 1.314]
```

By freezing the exact same weights and changing **one variable at a time**, `PyTorch → ONNX FP32` isolates the **execution engine** (same 4 bytes, C++ graph fusion), while `ONNX FP32 → ONNX INT8` isolates **precision** (4 bytes → 1 byte).

### Expected vs. measured

| Hypothesis | What I expected | What actually happened |
| :--- | :--- | :--- |
| **INT8 speed at `T=16`** | Smaller weights should run faster | **Actually slower** on both `p50` (`0.192` vs `0.182 ms`) and `p95` (`0.347` vs `0.247 ms`), with **`0.0806`** max logit drift. Dynamic quantization overhead dominates tiny `64 × 16` matmuls. |
| **Speedup as `T` grows** | Constant runtime gap across lengths | **Narrows from `11.3×` → `2.7×`** (`T=16 → 256`). At longer lengths, $O(T^2)$ attention math overtakes Python dispatch overhead. |
| **INT8 disk compression** | Minimal drop (81.5% of params are `nn.Embedding`) | **`3.64×` smaller** (`2.420 → 0.665 MB`). `onnxruntime 1.32`'s `quantize_dynamic` compressed the embedding `Gather` table too. |

---

## How it fits together

### Serving & observability pipeline

```mermaid
flowchart LR
    Client["Browser UI / curl"] --> API["FastAPI (src/api/app.py)\n/health · /inspect · /benchmark\nPydantic caps + request logging"]
    API --> Runner["ModelRunner Protocol\n(src/serving/runners.py)"]
    Runner --> PT["PyTorch Eager FP32\nmodels/scratch_transformer.pth"]
    Runner --> ORT32["ONNX Runtime FP32\nartifacts/chinna_bert*.onnx"]
    Runner --> ORT8["ONNX Runtime INT8\nartifacts/chinna_bert*int8.onnx"]
```

We export **two separate ONNX graphs** per precision: a lean `logits`-only graph for `/benchmark` (so copying attention tensors doesn't skew latency), and an `(logits, attentions)` graph for `/inspect` so every runtime exposes full white-box telemetry.

### `chinna_BERT` from-scratch architecture (`628,226` params)

`vocab_size = 8000` · `context_size = 256` · `n_embd = 64` · `n_heads = 4` · `head_size = 16` · `n_blocks = 2` · `pad_id = 0`

```mermaid
flowchart TD
    In["input_ids (B, T) + attention_mask (B, T)\nSentencePiece BPE (lowercased, HTML-stripped)"]
    Emb["Token Embedding (8000 × 64, padding_idx=0)\n+ Learned Position Embedding (256 × 64)"]
    B0["Block 0 (Pre-LN)\nx = x + MHA(ln1(x), mask)   [4 heads × 16]\nx = x + FFN(ln2(x))         [64 → 256 → 64]"]
    B1["Block 1 (Pre-LN)\nx = x + MHA(ln1(x), mask)   [4 heads × 16]\nx = x + FFN(ln2(x))         [64 → 256 → 64]"]
    LN["Final LayerNorm (ln_f)"]
    Pool["Masked Mean Pooling\nmask.unsqueeze(-1).to(x.dtype)\nclamp denominator ≥ 1.0 → (B, 64)"]
    Head["Linear Classification Head (64 → 2)\nlogits (B, 2)"]
    Attn["Stacked Attention Weights\n(B, 2, 4, T, T) when return_attention=True"]

    In --> Emb --> B0 --> B1 --> LN --> Pool --> Head
    B0 -.-> Attn
    B1 -.-> Attn
```

Three design choices from the scratch build:
- **Pre-LN residual blocks** keep a clean gradient highway from input to output (requiring the final `ln_f` after Block 1) and stabilize training over Post-LN.
- **SentencePiece BPE (`8k` vocab)** replaced an initial character-level attempt that plateaued near `~50%` because `256` chars fits too little context; BPE jumped held-out accuracy to **`84.59%`**.
- **Masked mean pooling** zeros `<pad>` vectors before averaging across real tokens, casting `mask` to `x.dtype` for ONNX compatibility and clamping the denominator `≥ 1.0` to prevent `0/0 → NaN`.

---

## Tradeoffs & bugs I hit

- **Catching a silent 58.5% checkpoint mismatch:** When an obviously positive review came back `48% positive / 52% negative`, a quick check on 200 IMDB reviews showed real accuracy had dropped to `58.5%`. The saved tokenizer and checkpoint had drifted out of sync. Moving training into a standalone `scripts/train.py` that reuses the exact serving `ChinnaBERT` and `preprocess_text` (no training/serving skew) and saves only the best validation-loss checkpoint restored accuracy to **`84.59%`**.
- **Two ONNX graphs instead of one:** Returning `(logits, attentions)` from a single graph would mix attention-tensor copy overhead into latency benchmarks. Splitting the export into a `logits`-only graph and an `(logits, attentions)` graph keeps the hot serving path clean.
- **Stripping ~2.5 GB of unused CUDA libs from Docker:** On macOS, `torch` is small, but Linux PyPI pulls 19 NVIDIA/CUDA/Triton packages by default. Pinning an explicit `pytorch-cpu` index in `pyproject.toml` (with `marker = "sys_platform == 'linux'"`) kept the compressed Docker image at **`281 MB`**.
- **Training/serving skew & variable-length serving:** The original `backend/inference.py` skipped lowercasing/HTML stripping (even though SentencePiece was trained on cleaned text) and always right-padded single requests to `256` tokens. The new `src/model/` pipeline matches training preprocessing and runs `B = 1` requests at their true sequence length `T ≤ 256`.
- **Why the ~9 MB weights are committed:** All `chinna_BERT` weights (`2.9 MB`) and ONNX exports (`6.2 MB`) live in git so `git clone && uv run pytest` and GitHub Actions CI work with zero external downloads or credentials. For larger production models, I'd store them in S3, DVC, or Hugging Face Hub.

---

## Full benchmark & verification details

### CPU latency sweep (Apple Silicon ARM · `batch=1` · 10 warmup / 100 measured runs)

| Backend | Seq Len | p50 (ms) | p95 (ms) | Mean (ms) | Py Peak Alloc (KB) | Artifact (MB) | Max Abs Diff |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `pytorch` | 16 | 2.056 | 2.484 | 2.152 | 9.1 | 2.415 | 0.000000 |
| `onnx_fp32` | 16 | 0.182 | 0.247 | 0.187 | 5.4 | 2.420 | 0.000000 |
| `onnx_int8` | 16 | 0.192 | 0.347 | 0.207 | 3.6 | 0.665 | 0.080557 |
| `pytorch` | 32 | 2.033 | 2.231 | 2.052 | 6.8 | 2.415 | 0.000000 |
| `onnx_fp32` | 32 | 0.278 | 0.302 | 0.278 | 2.8 | 2.420 | 0.000000 |
| `onnx_int8` | 32 | 0.245 | 0.486 | 0.268 | 2.8 | 0.665 | 0.018685 |
| `pytorch` | 64 | 2.100 | 2.221 | 2.099 | 5.5 | 2.415 | 0.000000 |
| `onnx_fp32` | 64 | 0.456 | 0.621 | 0.499 | 3.3 | 2.420 | 0.000000 |
| `onnx_int8` | 64 | 0.363 | 0.551 | 0.405 | 3.2 | 0.665 | 0.009206 |
| `pytorch` | 128 | 2.391 | 2.592 | 2.393 | 5.9 | 2.415 | 0.000000 |
| `onnx_fp32` | 128 | 0.822 | 0.988 | 0.808 | 4.2 | 2.420 | 0.000000 |
| `onnx_int8` | 128 | 0.697 | 0.808 | 0.693 | 4.1 | 0.665 | 0.006517 |
| `pytorch` | 256 | 3.902 | 4.296 | 3.958 | 4.9 | 2.415 | 0.000000 |
| `onnx_fp32` | 256 | 1.426 | 1.525 | 1.425 | 6.3 | 2.420 | 0.000000 |
| `onnx_int8` | 256 | 1.314 | 1.425 | 1.321 | 6.2 | 0.665 | 0.029001 |

*(Note: `Py Peak Alloc (KB)` uses `tracemalloc`, so it tracks Python heap allocations rather than C++ ONNX Runtime memory.)*

### Deterministic invariants & API contract tests (`36/36` passing in CI)

| Suite | What it proves |
| :--- | :--- |
| `tests/test_model.py` (10) | Output & attention shapes across `(B, T)`, attention rows sum to `1.0`, **padding-mask invariance** (`0.0` weight on `<pad>` + mutating masked IDs leaves logits unchanged), determinism in `.eval()`, finite values, `T > 256` rejection, tokenizer preprocessing/empty guard |
| `tests/test_parity.py` (9) | All 4 `.onnx` graphs pass `onnx.checker`, PyTorch FP32 ↔ ONNX FP32 parity (`atol=1e-4`) across `T ∈ [16, 64, 256]`, INT8 finite & drift check |
| `tests/test_runners.py` (7) | Identical `ModelRunner` contract across `pytorch`, `onnx_fp32`, and `onnx_int8` |
| `tests/test_api.py` (10) | FastAPI `TestClient` happy paths + `400`/`422` validation for bad backend, oversized text, empty preprocessed text, `seq_len > 256`, and capped run counts |

---

## Try it with `curl`

Inspect a single forward pass:
```sh
curl -s -X POST https://transformer-observability-and-serving-lab.onrender.com/inspect \
  -H "Content-Type: application/json" \
  -d '{"text": "What a wonderful movie! The acting was amazing.", "backend": "onnx_fp32"}'
```

Trigger a bounded live CPU benchmark sweep:
```sh
curl -s -X POST https://transformer-observability-and-serving-lab.onrender.com/benchmark \
  -H "Content-Type: application/json" \
  -d '{"seq_lengths": [16, 64, 256], "backends": ["pytorch", "onnx_fp32", "onnx_int8"], "warmup_runs": 3, "measure_runs": 10}'
```

## Run locally

```sh
# Install dependencies with uv
uv sync

# Lint, format check, and run all 36 tests
uv run ruff check src scripts tests
uv run pytest -v

# Start the API + interactive workbench (http://localhost:8000)
uv run uvicorn src.api.app:app --reload

# Or run via Docker Compose
docker compose up --build -d
```

Re-export ONNX graphs or re-run benchmarks:
```sh
uv run python -m scripts.export_onnx
uv run python -m scripts.benchmark
```

## Repo layout

```text
├── src/
│   ├── model/         # Config, attention (with optional weight tap), blocks, ChinnaBERT, tokenizer
│   ├── serving/       # ModelRunner protocol, PyTorch & ONNX Runtime runners, stage timing
│   └── api/           # FastAPI app, Pydantic schemas, static workbench UI
├── scripts/           # train.py, export_onnx.py, benchmark.py
├── tests/             # test_model.py, test_parity.py, test_runners.py, test_api.py
├── artifacts/         # Exported FP32 & INT8 ONNX graphs + saved benchmark CSV/MD
├── models/            # chinna_BERT checkpoint + SentencePiece tokenizer
├── notebooks/         # Original from-scratch training notebook (bert_scratch.ipynb)
├── docs/              # Engineering notes & README screenshots
├── .github/workflows/ # CI: ruff check, ruff format --check, pytest, docker build
├── Dockerfile         # Multi-stage CPU-only image, non-root user, exec-form CMD
└── docker-compose.yml # Local run with /health check
```

## Stack & notes

- **Model & Serving:** Python 3.13, PyTorch (CPU wheel in Linux), SentencePiece, ONNX, ONNX Runtime (dynamic INT8), NumPy.
- **API & UI:** FastAPI, Pydantic, Uvicorn, single-file HTML/CSS/JS.
- **Tooling & Ops:** `uv`, `pytest`, `ruff`, Docker (multi-stage, non-root), GitHub Actions CI, Render.
- **[docs/notes.md](docs/notes.md):** running notes as I built and debugged this.
