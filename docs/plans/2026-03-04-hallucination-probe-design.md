# Hallucination Probe MVP — Architecture Design

## What This Project Does

This project detects hallucinations in LLM-generated text in real-time using linear probes on model hidden states. Inspired by [obalcells/hallucination_probes](https://github.com/obalcells/hallucination_probes).

The core idea: when a language model generates a hallucinated entity (a wrong name, date, or fact), its internal hidden states look different from when it generates a supported fact. We train a tiny linear classifier on those hidden states to detect hallucinations as they happen.

## How It Works (End-to-End)

```
1. LOAD PROMPTS (from HuggingFace)
   Pull prompt datasets from HF Hub
   e.g. obalcells/longfact-augmented-prompts
        |
        v
2. GENERATE COMPLETIONS (on Modal GPU)
   Run Llama 3.1 8B on each prompt to produce completions
   Push results to HF as a dataset with 'conversation' field
   e.g. [{role: "user", content: prompt}, {role: "assistant", content: completion}]
        |
        v
3. ANNOTATE (Service 1 — Annotator)
   Pull the completions dataset from HF
   Claude API + web search labels each entity span
   as "Supported", "Not Supported", or "Insufficient Information"
   Push annotated dataset back to HF
        |
        v
4. TRAIN PROBE (Service 2 — Trainer)
   Pull annotated dataset from HF (e.g. obalcells/longfact-annotations)
   Load Llama 8B on GPU, hook into a target layer
   Extract hidden states for each token
   Train nn.Linear(4096, 1) to predict hallucination
   Output: probe_weights.pt + probe_config.json
        |
        v
5. SERVE (Service 3 — Inference + UI)
   Load Llama 8B + probe on Modal GPU
   User sends prompt -> model generates -> probe scores each token
   Streamlit shows color-coded tokens in real-time
```

### HuggingFace Datasets Used

The reference project provides pre-built datasets that can be used directly:

| Dataset | What it contains | Use |
|---------|-----------------|-----|
| `obalcells/longfact-augmented-prompts` | Prompts for eliciting long-form factual text | Input to completion generation |
| `obalcells/longfact-annotations` | Completions with token-level hallucination labels | Training data (can skip steps 1-3) |
| `obalcells/longfact-augmented-annotations` | Extended annotations dataset | Training data |
| `obalcells/healthbench-annotations` | Medical text annotations | Evaluation data |
| `obalcells/triviaqa-balanced` | Short-form QA with labels | Training/evaluation data |

**Shortcut for MVP:** You can skip steps 1-3 entirely by using the pre-annotated datasets (e.g. `obalcells/longfact-annotations` with subset `Meta-Llama-3.1-8B-Instruct`). The annotation pipeline is needed when you want to annotate new data or different models.

## Architecture: Three Independent Services

```
  HuggingFace Hub (datasets)
  ========================
  prompts -> completions -> annotations
      |           |              |
      v           v              v
+-------------------+     +--------------------+     +-----------------------+
|  1. ANNOTATOR     |     |  2. PROBE TRAINER  |     |  3. INFERENCE + UI    |
|  (Claude API)     |---->|  (Modal GPU)       |---->|  (Modal + Streamlit)  |
|                   |     |                    |     |                       |
|  Input: HF dataset|     |  Input: HF dataset |     |  Input: user prompt   |
|    (completions)  |     |    (annotations)   |     |  Output: colored      |
|  Output: HF dataset|    |  Output: probe     |     |    tokens + scores    |
|    (annotations)  |     |    weights (.pt)   |     |                       |
+-------------------+     +--------------------+     +-----------------------+
```

Each service has its own directory, dependencies, and README. They communicate via HuggingFace Hub datasets (for annotation data) and PyTorch weight files (for trained probes). This matches the reference project's data flow.

---

## Service 1: Annotator

### Purpose

Pulls an LLM completions dataset from HuggingFace, uses Claude (with web search) to label entity spans as Supported, Not Supported, or Insufficient Information, and pushes the annotated dataset back to HuggingFace Hub.

### How It Works

1. Pull a completions dataset from HuggingFace Hub (must have a `conversation` field — list of `{role, content}` message dicts)
2. For each item, extract the prompt (second-to-last message) and completion (last message)
3. Send to Claude API with a structured annotation prompt asking it to identify entities and verify them via web search
4. Parse Claude's response into structured spans with labels and character positions
5. Fuzzy-match spans back to exact positions in the original text
6. Save results locally as JSONL (for resilience) and push annotated dataset to HuggingFace Hub
7. Supports resumption — skips items already annotated (checks local file + HF)

### Files

```
annotator/
  __init__.py
  client.py          # Claude API wrapper with web search tool use
  prompts.py         # Annotation prompt template (entity_annotation.prompt)
  parser.py          # Parse Claude's JSON response, validate spans
  aligner.py         # Fuzzy-match spans to original text positions
  runner.py          # Async batch processing, HF push, resumption
  models.py          # Pydantic data models (AnnotatedSpan, DatasetItem)
  requirements.txt
  README.md
```

### Data Models

These match the reference project's format so our annotated datasets are compatible with their trainer:

```python
class AnnotatedSpan(BaseModel):
    span: str              # The entity text (e.g., "Munich")
    index: int | None      # Character start index in the completion text
    label: str | None      # "Supported" | "Not Supported" | "Insufficient Information"
    reasoning: str         # Why Claude labeled it this way

class DatasetItem(BaseModel):
    conversation: list[dict]      # [{role: "user", content: ...}, {role: "assistant", content: ...}]
    annotations: list[AnnotatedSpan] | None = None  # Added by the annotator
    # All other fields from the source HF dataset are preserved automatically
```

### HuggingFace Dataset Format

```python
# Input dataset (pulled from HF): must have 'conversation' field
# Example: obalcells/generations, subset "healthbench_subset"
{
  "conversation": [
    {"role": "user", "content": "Tell me about Albert Einstein"},
    {"role": "assistant", "content": "Albert Einstein was born in 1879 in Munich..."}
  ]
}

# Output dataset (pushed to HF): same structure + 'annotations' field
{
  "conversation": [
    {"role": "user", "content": "Tell me about Albert Einstein"},
    {"role": "assistant", "content": "Albert Einstein was born in 1879 in Munich..."}
  ],
  "annotations": [
    {"span": "1879", "index": 42, "label": "Supported", "reasoning": "..."},
    {"span": "Munich", "index": 50, "label": "Not Supported", "reasoning": "Born in Ulm, not Munich"}
  ]
}
```

### Label Mapping (for Probe Training)

The trainer maps these text labels to numeric values:

| Annotation Label | Probe Label | Meaning |
|-----------------|-------------|---------|
| `Supported` / `S` | 0.0 | Token is factually correct |
| `Not Supported` / `NS` | 1.0 | Token is hallucinated |
| `Insufficient Information` | 1.0 | Treat as hallucinated for training |
| `N/A` / `None` | -100.0 | Ignored during training |

### CLI Usage

```bash
# Annotate a HuggingFace dataset using Claude
python scripts/run_annotation.py \
  --model_id claude-sonnet-4-20250514 \
  --hf_dataset_name "obalcells/generations" \
  --hf_dataset_subset "Meta-Llama-3.1-8B-Instruct" \
  --hf_dataset_split "test" \
  --output_hf_dataset_name "your-org/your-annotations" \
  --output_hf_dataset_subset "Meta-Llama-3.1-8B-Instruct" \
  --parallel true \
  --max_concurrent_tasks 10
```

### Key Design Decisions

- **HuggingFace in, HuggingFace out.** All data flows through HF Hub. Local JSONL is just for crash recovery.
- **Claude model:** Use `claude-sonnet-4-20250514` for cost-efficiency. Claude Opus for higher accuracy if budget allows.
- **Web search:** Claude's built-in web search tool for entity verification. No external search API needed.
- **Concurrency:** Async processing with configurable concurrency (default 10-25 concurrent API calls).
- **Resumption:** Deduplicates against both local JSONL and existing HF dataset. Safe to re-run.
- **Fuzzy matching:** Spans returned by Claude may not exactly match the original text. Use fuzzy string matching (like `difflib.SequenceMatcher`) to align them to exact character positions.

### Dependencies

```
anthropic>=0.40.0
pydantic>=2.0
datasets              # HuggingFace datasets library
```

---

## Service 2: Probe Trainer

### Purpose

Loads Llama 3.1 8B, extracts hidden states from a target layer, and trains a linear probe to predict per-token hallucination from those activations.

### How It Works

1. Load annotated dataset from HuggingFace Hub (e.g. `obalcells/longfact-annotations`, subset `Meta-Llama-3.1-8B-Instruct`)
2. Load Llama 3.1 8B with a forward hook on a target layer (e.g., layer 16 of 32)
3. Run each annotated example through the model, capture hidden states
4. For each token, create a training pair: `(hidden_state_vector, hallucination_label)`
5. Train `nn.Linear(4096, 1)` with binary cross-entropy loss
6. Evaluate with AUROC, precision, recall
7. Save trained probe weights + config

### Files

```
trainer/
  __init__.py
  dataset.py             # Tokenized dataset with token-level labels for probe training
  dataset_converters.py  # Convert different HF dataset formats to unified ProbingItem format
  model.py               # ValueHeadProbe class (linear head on hidden states)
  train.py               # Training script using HuggingFace Trainer
  evaluate.py            # Evaluation: AUROC, precision/recall at thresholds
  config.py              # Training config dataclass
  modal_app.py           # Modal deployment for GPU training
  requirements.txt
  README.md
```

### Dataset Converters

Different HuggingFace datasets have slightly different formats. The `dataset_converters.py` module handles this, converting each format into a unified `ProbingItem`:

```python
@dataclass
class AnnotatedSpan:
    span: str          # Entity text
    label: float       # 0.0 = supported, 1.0 = hallucinated, -100.0 = ignore
    index: int         # Character position in completion

@dataclass
class ProbingItem:
    prompt: str        # User message
    completion: str    # Assistant message (the text being probed)
    spans: list[AnnotatedSpan]
```

Converter functions:
- `prepare_longform_dataset()` — For LongFact/LongFact++ annotations (main format)
- `prepare_triviaqa()` — For TriviaQA balanced dataset (whole-completion labels)
- `get_prepare_function(hf_repo, subset)` — Auto-selects the right converter based on dataset name

### ValueHeadProbe (Core Class)

This is the heart of the project. It's a simple concept:

```python
class ValueHeadProbe(nn.Module):
    """
    Hooks into layer N of a language model.
    Captures the hidden state at that layer.
    Runs it through a linear head to predict hallucination probability.
    """
    def __init__(self, model, layer_idx: int):
        super().__init__()
        self.model = model
        self.layer_idx = layer_idx

        # The probe itself: one linear layer
        # hidden_size is 4096 for Llama 8B
        hidden_size = model.config.hidden_size
        self.value_head = nn.Linear(hidden_size, 1)

        # Hook to capture hidden states
        self._hidden_states = None
        target_layer = model.model.layers[layer_idx]
        target_layer.register_forward_hook(self._hook_fn)

    def _hook_fn(self, module, input, output):
        """Capture hidden states from the target layer."""
        # output is a tuple; first element is the hidden state tensor
        self._hidden_states = output[0]

    def forward(self, input_ids, attention_mask):
        """Run input through model, then probe the hidden states."""
        # Forward pass through the LLM (no grad on the LLM itself)
        with torch.no_grad():
            self.model(input_ids=input_ids, attention_mask=attention_mask)

        # hidden_states shape: (batch, seq_len, hidden_size)
        hidden_states = self._hidden_states

        # Probe prediction: (batch, seq_len, 1) -> squeeze -> (batch, seq_len)
        logits = self.value_head(hidden_states).squeeze(-1)
        return logits  # Apply sigmoid for probability
```

### Training Config

Datasets are specified as HuggingFace repos with subsets and splits, not local files:

```yaml
# configs/train_config.yaml
probe_config:
  probe_id: "llama3_1_8b_linear"
  model_name: "meta-llama/Llama-3.1-8B-Instruct"
  layer: 16                      # Which layer to probe

# Hyperparameters
per_device_train_batch_size: 4
per_device_eval_batch_size: 4
probe_head_lr: 1e-3
max_steps: 1000
eval_steps: 100
logging_steps: 10
seed: 42

# Training datasets — pulled from HuggingFace Hub
train_datasets:
  - dataset_id: "llama3_1_8b_longfact_train"
    hf_repo: "obalcells/longfact-annotations"
    subset: "Meta-Llama-3.1-8B-Instruct"
    split: "train"
    max_length: 1536
    pos_weight: 10.0             # Upweight hallucinated tokens (they're rarer)
    neg_weight: 10.0

  - dataset_id: "llama3_1_8b_longfact_augmented_train"
    hf_repo: "obalcells/longfact-augmented-annotations"
    subset: "Meta-Llama-3.1-8B-Instruct"
    split: "train"
    max_length: 1536
    pos_weight: 10.0
    neg_weight: 10.0

# Evaluation datasets
eval_datasets:
  - dataset_id: "llama3_1_8b_longfact_test"
    hf_repo: "obalcells/longfact-annotations"
    subset: "Meta-Llama-3.1-8B-Instruct"
    split: "test"
    max_length: 1536

output_dir: "data/probes/llama8b_linear"
```

### Key Design Decisions

- **Linear probe only for MVP.** No LoRA. A single `nn.Linear(4096, 1)` is the simplest possible probe and the reference project shows it works well.
- **Frozen LLM.** The base model weights are never updated. Only the linear head trains. This means training is fast and cheap (~minutes, not hours).
- **Layer selection.** Middle-to-late layers tend to work best. Layer 16 of 32 is a good starting point. Make it configurable.
- **Binary labels.** Each token is 0 (not hallucinated) or 1 (hallucinated). Tokens not in any annotated span can be labeled 0 (default) or ignored during training (configurable).

### Dependencies

```
torch>=2.0
transformers>=4.40
modal
wandb           # experiment tracking
pyyaml
```

---

## Service 3: Inference + UI

### Purpose

Runs the trained probe at inference time. User types a prompt, the model generates text, and each token gets a hallucination confidence score displayed in real-time via a Streamlit UI.

### How It Works

**Backend (Modal):**
1. Load Llama 3.1 8B + trained probe weights on a GPU
2. Accept a prompt via HTTP endpoint
3. Generate text token-by-token
4. At each step, capture hidden state from the probed layer
5. Run through linear probe head -> sigmoid -> hallucination probability
6. Stream back `{token, probability}` pairs

**Frontend (Streamlit):**
1. Text input for the user's prompt
2. "Generate" button triggers a request to the Modal backend
3. Tokens stream in and are displayed with color coding:
   - Green (prob < 0.3): likely factual
   - Yellow (0.3 <= prob < 0.6): uncertain
   - Red (prob >= 0.6): likely hallucinated
4. Show aggregate stats: total tokens, % flagged, average confidence

### Files

```
inference/
  __init__.py
  modal_backend.py   # Modal app: loads model + probe, serves /generate
  probe_loader.py    # Load probe weights, attach to model layer
  requirements.txt
  README.md

app/
  streamlit_app.py   # Main Streamlit application
  components.py      # Color-coded token rendering
  requirements.txt
  README.md
```

### API Contract

```
POST /generate
Content-Type: application/json

Request:
{
  "prompt": "Tell me about the history of quantum computing",
  "max_tokens": 512,
  "temperature": 0.7
}

Response: Server-Sent Events (streaming)
data: {"token": "Quantum", "prob": 0.03}
data: {"token": " computing", "prob": 0.02}
data: {"token": " was", "prob": 0.01}
data: {"token": " pioneered", "prob": 0.05}
data: {"token": " in", "prob": 0.01}
data: {"token": " 1965", "prob": 0.82}
...
data: {"done": true, "total_tokens": 247, "flagged_pct": 0.12}
```

### Streamlit UI Layout

```
+--------------------------------------------------+
|  Hallucination Probe Demo                        |
+--------------------------------------------------+
|                                                  |
|  Prompt: [________________________] [Generate]   |
|                                                  |
|  Generated text:                                 |
|  Quantum computing was pioneered in [1965]...    |
|  (green)  (green)   (green) (green)  (red)       |
|                                                  |
|  Stats: 247 tokens | 12% flagged | avg: 0.08    |
|                                                  |
|  Legend: [green] supported  [yellow] uncertain   |
|          [red] likely hallucinated               |
+--------------------------------------------------+
```

### Key Design Decisions

- **vLLM for inference.** Faster than raw HuggingFace generate. The reference project uses it.
- **Streaming.** Tokens appear one at a time with their color. Users see hallucinations flagged in real-time.
- **Server-Sent Events (SSE).** Simple streaming protocol. Streamlit can consume SSE via `requests` with `stream=True`.

### Dependencies

```
# inference/
modal
vllm
torch>=2.0
transformers>=4.40

# app/
streamlit>=1.30
requests
```

---

## Full Project Structure

```
linear-probes/
|
+-- annotator/                   # Service 1: Claude-based annotation
|   +-- __init__.py
|   +-- client.py
|   +-- prompts.py
|   +-- parser.py
|   +-- aligner.py
|   +-- runner.py
|   +-- models.py
|   +-- requirements.txt
|   +-- README.md
|
+-- trainer/                     # Service 2: Probe training on GPU
|   +-- __init__.py
|   +-- dataset.py
|   +-- model.py
|   +-- train.py
|   +-- evaluate.py
|   +-- config.py
|   +-- modal_app.py
|   +-- requirements.txt
|   +-- README.md
|
+-- inference/                   # Service 3a: Inference backend
|   +-- __init__.py
|   +-- modal_backend.py
|   +-- probe_loader.py
|   +-- requirements.txt
|   +-- README.md
|
+-- app/                         # Service 3b: Streamlit frontend
|   +-- streamlit_app.py
|   +-- components.py
|   +-- requirements.txt
|   +-- README.md
|
+-- configs/
|   +-- train_config.yaml
|   +-- eval_config.yaml
|
+-- data/                        # Local data (gitignored) — cache/fallback only
|   +-- annotations/             # Local JSONL cache for annotation resilience
|   +-- probes/                  # Trained probe weights (.pt + config.json)
|
+-- scripts/
|   +-- run_generation.py        # CLI: generate completions from HF prompts on Modal
|   +-- run_annotation.py        # CLI: annotate completions with Claude, push to HF
|   +-- run_training.py          # CLI: train probe on HF annotated datasets
|   +-- run_inference.py         # CLI: deploy inference backend
|
+-- .env.example
+-- .gitignore
+-- pyproject.toml
+-- README.md
```

---

## Prerequisites & Environment Setup

### Accounts Needed

1. **Anthropic API key** — for the annotation pipeline (Claude)
2. **HuggingFace token** — to download Llama 3.1 8B (gated model, need access)
3. **Modal account** — for GPU compute (training + inference). Free tier gives $30 credits.
4. **W&B account** (optional) — for experiment tracking during training

### Environment Variables

```bash
# .env
ANTHROPIC_API_KEY=sk-ant-...
HF_TOKEN=hf_...              # Read access (download Llama, pull datasets)
HF_WRITE_TOKEN=hf_...        # Write access (push annotated datasets to HF Hub)
WANDB_API_KEY=...             # optional — experiment tracking
```

### Python Version

Python 3.10+ (recommended: use `uv` for dependency management, like the reference project).

---

## How to Run (Step by Step)

### Quick Start (using pre-annotated data)

If you just want to train a probe and see it work, you can skip annotation entirely. The reference project provides pre-annotated datasets on HuggingFace:

```bash
# Step 1: Train the probe (pulls annotated data from HF automatically)
python scripts/run_training.py --config configs/train_config.yaml

# Step 2: Deploy inference + UI
cd inference && modal deploy modal_backend.py
cd app && streamlit run streamlit_app.py
```

### Full Pipeline (generating your own annotations)

#### Step 1: Generate completions from prompts

Pull prompts from HuggingFace and generate completions using Llama 3.1 8B on Modal:

```bash
python scripts/run_generation.py \
  --model_name meta-llama/Llama-3.1-8B-Instruct \
  --hf_prompt_dataset "obalcells/longfact-augmented-prompts" \
  --hf_prompt_split "test" \
  --output_hf_dataset_name "your-org/your-generations" \
  --output_hf_dataset_subset "Meta-Llama-3.1-8B-Instruct"
```

This produces a HF dataset where each row has a `conversation` field:
```json
{"conversation": [
  {"role": "user", "content": "Tell me about the history of..."},
  {"role": "assistant", "content": "The history of..."}
]}
```

#### Step 2: Annotate with Claude

Run the annotation pipeline — pulls completions from HF, labels with Claude, pushes back to HF:

```bash
python scripts/run_annotation.py \
  --model_id claude-sonnet-4-20250514 \
  --hf_dataset_name "your-org/your-generations" \
  --hf_dataset_subset "Meta-Llama-3.1-8B-Instruct" \
  --hf_dataset_split "test" \
  --output_hf_dataset_name "your-org/your-annotations" \
  --output_hf_dataset_subset "Meta-Llama-3.1-8B-Instruct" \
  --parallel true \
  --max_concurrent_tasks 10
```

#### Step 3: Train the probe

Edit `configs/train_config.yaml` to point at your annotated HF datasets, then:

```bash
python scripts/run_training.py --config configs/train_config.yaml
```

#### Step 4: Deploy inference + UI

```bash
# Deploy the Modal backend
cd inference && modal deploy modal_backend.py

# Run the Streamlit frontend
cd app && streamlit run streamlit_app.py
```

---

## Key Concepts for Engineers New to This

### What is a linear probe?

A linear probe is a single linear layer (`y = Wx + b`) trained on top of a frozen model's internal representations. It's the simplest possible classifier you can train on neural network activations. If a linear probe can detect hallucinations from hidden states, it means the model's internal representations already encode whether it's hallucinating — we're just learning to read that signal.

### What are hidden states?

As a language model processes text, each layer transforms the input into a vector representation (the "hidden state"). For Llama 8B, each token at each layer has a 4096-dimensional hidden state vector. We hook into one specific layer and capture these vectors.

### What is a forward hook?

PyTorch lets you attach a function to any layer that runs every time data passes through it. We use this to capture hidden states without modifying the model's code. It's like a tap on a wire — we observe the signal without changing it.

### Why does this work?

Research shows that LLMs have internal representations of uncertainty and factual knowledge. When a model generates something it "knows" is uncertain or wrong, the hidden states reflect this — even if the generated text sounds confident. The linear probe learns to detect this pattern.

---

## Risks & Limitations

- **Probe accuracy depends on annotation quality.** If Claude mislabels spans, the probe learns wrong patterns. The annotation prompt is critical.
- **Layer selection matters.** Different layers encode different things. You may need to experiment with which layer gives the best probe accuracy.
- **Domain transfer.** A probe trained on LongFact-style factual questions may not generalize to code, creative writing, or other domains.
- **Llama 8B is the probed model.** The probe only works on the same model it was trained on. It won't detect hallucinations in GPT-4 or Claude.
- **Cost.** Claude annotation costs money per API call. Modal GPU time costs money. Budget accordingly.
