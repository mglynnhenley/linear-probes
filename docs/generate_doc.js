const fs = require("fs");
const {
  Document, Packer, Paragraph, TextRun, Table, TableRow, TableCell,
  Header, Footer, AlignmentType, LevelFormat, HeadingLevel,
  BorderStyle, WidthType, ShadingType, PageNumber, PageBreak,
} = require("docx");

// ── Constants ─────────────────────────────────────────────────────────────────

const PAGE_WIDTH = 12240;
const MARGINS = { top: 1440, right: 1440, bottom: 1440, left: 1440 };
const CONTENT_WIDTH = PAGE_WIDTH - MARGINS.left - MARGINS.right;

const C = {
  primary: "1A3C5E",
  secondary: "2874A6",
  accent: "3498DB",
  lightBg: "EBF5FB",
  midBg: "D4E6F1",
  dark: "1C2833",
  gray: "7F8C8D",
  lightGray: "BDC3C7",
  white: "FFFFFF",
  codeBg: "F8F9FA",
};

// ── Helpers ───────────────────────────────────────────────────────────────────

const border = (color = C.lightGray) => ({ style: BorderStyle.SINGLE, size: 1, color });
const cellBorders = (color) => ({ top: border(color), bottom: border(color), left: border(color), right: border(color) });
const cellPad = { top: 60, bottom: 60, left: 100, right: 100 };

function h1(text) { return new Paragraph({ heading: HeadingLevel.HEADING_1, children: [new TextRun(text)] }); }
function h2(text) { return new Paragraph({ heading: HeadingLevel.HEADING_2, children: [new TextRun(text)] }); }
function h3(text) { return new Paragraph({ heading: HeadingLevel.HEADING_3, children: [new TextRun(text)] }); }

function p(text, opts = {}) {
  const runs = Array.isArray(text) ? text : [new TextRun({ text, ...opts })];
  return new Paragraph({ children: runs, spacing: { after: 120 } });
}

function b(text) { return new TextRun({ text, bold: true }); }
function r(text, opts = {}) { return new TextRun({ text, ...opts }); }
function code(text) { return new TextRun({ text, font: "Courier New", size: 18, color: "2C3E50" }); }

function codeLine(text) {
  return new Paragraph({
    spacing: { before: 20, after: 20 },
    indent: { left: 360 },
    children: [new TextRun({ text, font: "Courier New", size: 18, color: "2C3E50" })],
  });
}
function codeBlock(lines) { return lines.map(codeLine); }

function bullet(text, ref = "bullets") {
  const runs = Array.isArray(text) ? text : [new TextRun(text)];
  return new Paragraph({ numbering: { reference: ref, level: 0 }, children: runs, spacing: { after: 60 } });
}

function numbered(text, ref = "numbers") {
  const runs = Array.isArray(text) ? text : [new TextRun(text)];
  return new Paragraph({ numbering: { reference: ref, level: 0 }, children: runs, spacing: { after: 60 } });
}

function space(pts = 120) { return new Paragraph({ spacing: { after: pts }, children: [] }); }
function pageBreak() { return new Paragraph({ children: [new PageBreak()] }); }

function headerRow(cells, widths) {
  return new TableRow({
    tableHeader: true,
    children: cells.map((text, i) => new TableCell({
      borders: cellBorders(C.secondary),
      width: { size: widths[i], type: WidthType.DXA },
      shading: { fill: C.primary, type: ShadingType.CLEAR },
      margins: cellPad,
      children: [new Paragraph({ children: [new TextRun({ text, bold: true, color: C.white, font: "Arial", size: 20 })] })],
    })),
  });
}

function dataRow(cells, widths, alt = false) {
  return new TableRow({
    children: cells.map((text, i) => new TableCell({
      borders: cellBorders("D5D8DC"),
      width: { size: widths[i], type: WidthType.DXA },
      shading: alt ? { fill: C.lightBg, type: ShadingType.CLEAR } : undefined,
      margins: cellPad,
      children: [new Paragraph({ children: [new TextRun({ text, font: "Arial", size: 20 })] })],
    })),
  });
}

function table(headers, rows, widths) {
  if (!widths) {
    const w = Math.floor(CONTENT_WIDTH / headers.length);
    widths = headers.map(() => w);
  }
  return new Table({
    width: { size: CONTENT_WIDTH, type: WidthType.DXA },
    columnWidths: widths,
    rows: [
      headerRow(headers, widths),
      ...rows.map((r, i) => dataRow(r, widths, i % 2 === 1)),
    ],
  });
}

// ── TITLE PAGE ────────────────────────────────────────────────────────────────

const titlePage = [
  space(2400),
  new Paragraph({
    alignment: AlignmentType.CENTER,
    spacing: { after: 200 },
    children: [new TextRun({ text: "Hallucination Probes", size: 60, bold: true, color: C.primary, font: "Arial" })],
  }),
  new Paragraph({
    alignment: AlignmentType.CENTER,
    spacing: { after: 100 },
    children: [new TextRun({ text: "Real-Time Hallucination Detection", size: 30, color: C.secondary, font: "Arial" })],
  }),
  new Paragraph({
    alignment: AlignmentType.CENTER,
    spacing: { after: 600 },
    children: [new TextRun({ text: "Using Linear Probes on LLM Hidden States", size: 30, color: C.secondary, font: "Arial" })],
  }),
  new Paragraph({
    alignment: AlignmentType.CENTER,
    children: [new TextRun({ text: "Technical Documentation  \u2022  v0.1.0  \u2022  March 2026", size: 22, color: C.gray, font: "Arial" })],
  }),
  pageBreak(),
];

// ── TABLE OF CONTENTS ─────────────────────────────────────────────────────────

const toc = [
  h1("Table of Contents"),
  space(60),
  ...[
    ["1.", "Overview", "Core concept, terminology, and design goals"],
    ["2.", "Architecture", "End-to-end pipeline, two training paths, data flow"],
    ["3.", "Project Structure", "Directory layout, key files"],
    ["4.", "Annotator Service", "Claude-based annotation with web search"],
    ["5.", "Trainer Service", "Probe model, training loop, dataset handling"],
    ["6.", "Extraction Pipeline", "Pre-extracting activations for fast iteration"],
    ["7.", "Inference Service", "Modal backend, HTTP API, Streamlit frontend"],
    ["8.", "Data Types & Configuration", "Dataclasses, configs, label mapping"],
    ["9.", "Shared Utilities", "Model loading, file I/O, string matching, parsing"],
    ["10.", "HuggingFace Datasets", "Dataset formats, converters, supported sources"],
    ["11.", "Setup & Usage", "Prerequisites, installation, CLI reference"],
    ["12.", "Dependencies", "Core and optional packages"],
  ].map(([num, title, desc]) =>
    p([b(`${num} ${title}  `), r(`\u2014  ${desc}`, { color: C.gray })])
  ),
  pageBreak(),
];

// ── 1. OVERVIEW ───────────────────────────────────────────────────────────────

const sec1 = [
  h1("1. Overview"),
  p("This project detects hallucinations in LLM-generated text in real time by training lightweight linear probes on model hidden states. When a language model generates a hallucinated claim (a wrong name, date, or fact), its internal hidden states differ measurably from when it generates a supported fact. A single-layer linear classifier trained on those hidden states can detect hallucinations as they happen, token by token."),
  space(),

  h2("Core Concept"),
  p([
    r("A "), b("linear probe"), r(" is a single linear layer ("),
    code("nn.Linear(4096, 1)"),
    r(") trained on top of a frozen language model\u2019s internal representations. The base model (Llama 3.1 8B) is never fine-tuned. Only the probe head is trained. If the probe achieves high AUROC on a held-out test set, it means the model\u2019s internal representations already encode whether it is hallucinating \u2014 the probe simply learns to read that signal."),
  ]),
  space(),

  h2("Design Goals"),
  bullet("Detect hallucinations at generation time, not after the fact"),
  bullet("Minimal overhead: a single linear layer adds negligible latency"),
  bullet("Decoupled services: annotation, training, and inference are independent"),
  bullet("Reproducible: all data flows through versioned HuggingFace Hub datasets"),
  bullet("Fast iteration: extraction pipeline enables training probes on multiple layers without re-running the model"),
  space(),

  h2("Key Terminology"),
  table(
    ["Term", "Definition"],
    [
      ["Hidden states", "Internal vector representations at each transformer layer. Llama 3.1 8B produces a 4096-dimensional vector per token per layer."],
      ["Forward hook", "A PyTorch callback registered on a layer that captures hidden states during inference without modifying the model."],
      ["AUROC", "Area Under the Receiver Operating Characteristic curve. Primary metric: 1.0 = perfect, 0.5 = random."],
      ["Annotation", "The process of labeling entity spans in LLM output as Supported, Not Supported, or Insufficient Information."],
      ["ProbingItem", "A single training example: prompt text, completion text, and a list of labeled spans."],
      ["ValueHeadProbe", "The core probe class: hooks into a model layer and runs hidden states through a linear head."],
    ],
    [2800, 6560],
  ),
  space(),
];

// ── 2. ARCHITECTURE ───────────────────────────────────────────────────────────

const sec2 = [
  pageBreak(),
  h1("2. Architecture"),
  p("The system is composed of three independent services that communicate via HuggingFace Hub datasets and PyTorch weight files. Each stage can be run independently."),
  space(),

  h2("End-to-End Pipeline"),
  table(
    ["Stage", "Script", "Input", "Output"],
    [
      ["1. Generate", "run_generation.py", "HF prompt dataset", "HF dataset with conversations"],
      ["2. Annotate", "run_annotation.py", "HF completions dataset", "HF dataset with span annotations"],
      ["3a. Train (integrated)", "run_training.py", "HF annotated dataset", "Probe weights (.pt)"],
      ["3b. Extract activations", "run_extraction.py", "HF annotated dataset", "Per-sample .pt activation files"],
      ["3c. Train (on extractions)", "run_probe_training.py", "Pre-extracted .pt files", "Probe weights (.pt)"],
      ["4. Serve", "modal_backend.py", "User prompt + probe weights", "Tokens with hallucination scores"],
    ],
    [1600, 2600, 2600, 2560],
  ),
  space(),
  p([
    b("Shortcut: "), r("Steps 1\u20132 can be skipped by using pre-annotated datasets from HuggingFace (e.g. "),
    code("obalcells/longfact-annotations"), r(")."),
  ]),
  space(),

  h2("Two Training Paths"),
  p([b("Integrated (3a): "), r("Loads the full model, tokenizes on-the-fly, and extracts hidden states during each training step. Simple but re-runs the model every epoch.")]),
  p([b("Extraction-based (3b + 3c): "), r("Pre-extracts hidden states from multiple layers to a Modal Volume, then trains lightweight probes per-layer without loading the base model. Enables faster iteration and multi-layer experimentation.")]),
  space(),
  table(
    ["Aspect", "Integrated (train.py)", "Extraction Pipeline"],
    [
      ["Activations", "Computed each forward pass", "Pre-computed, reused across runs"],
      ["Multi-layer", "One layer per training run", "Extract N layers, train each independently"],
      ["GPU required", "A10G (full model in memory)", "A10G for extraction, T4 for training"],
      ["Iteration speed", "Slower (model in the loop)", "Faster (just linear head on tensors)"],
      ["Storage cost", "Minimal", "Higher (.pt files per sample per layer)"],
    ],
    [2000, 3680, 3680],
  ),
  space(),

  h2("Data Flow"),
  numbered("Generation outputs conversations to HuggingFace Hub"),
  numbered("Annotation reads conversations, labels entity spans with Claude, pushes back to HF Hub"),
  numbered("Training reads annotated data from HF Hub, aligns labels to tokens, trains probe head"),
  numbered("Inference loads trained probe and serves via Modal HTTP endpoint + Streamlit UI"),
  space(),
];

// ── 3. PROJECT STRUCTURE ──────────────────────────────────────────────────────

const sec3 = [
  pageBreak(),
  h1("3. Project Structure"),
  space(60),
  table(
    ["Directory", "Purpose", "Key Files"],
    [
      ["annotator/", "Claude-based annotation with web search", "client.py, runner.py, aligner.py, parser.py, prompts.py, models.py"],
      ["trainer/", "Probe training: integrated and extraction-based", "model.py, train.py, dataset.py, activation_dataset.py, config.py, types.py, dataset_converters.py"],
      ["inference/", "Modal GPU backend for serving probes", "modal_backend.py, probe_loader.py"],
      ["app/", "Streamlit interactive frontend", "streamlit_app.py, components.py"],
      ["utils/", "Shared utilities", "model_utils.py, file_utils.py, string_utils.py, parsing.py, hooks.py"],
      ["scripts/", "CLI entry points for each pipeline stage", "run_generation.py, run_annotation.py, run_training.py, run_extraction.py, run_probe_training.py"],
      ["configs/", "YAML configuration files", "train_config.yaml, extraction_config.yaml, eval_config.yaml"],
      ["data/", "Local data directory (gitignored)", "Cache, probe weights, annotation JSONL"],
      ["docs/", "Documentation and design plans", "architecture.docx"],
    ],
    [1600, 3200, 4560],
  ),
  space(),

  h2("Key Files Reference"),
  table(
    ["File", "Description"],
    [
      ["trainer/model.py", "ValueHeadProbe class: hooks into model layers, linear head, save/load"],
      ["trainer/train.py", "Integrated training loop with weighted BCE loss and AUROC evaluation"],
      ["trainer/dataset.py", "TokenizedProbingDataset: tokenizes text, aligns spans to per-token labels"],
      ["trainer/activation_dataset.py", "ActivationDataset: loads pre-extracted .pt files for decoupled training"],
      ["trainer/dataset_converters.py", "Converts HF dataset formats (LongFact, TriviaQA) to unified ProbingItem"],
      ["trainer/config.py", "TrainingConfig, ExtractionConfig, ProbeConfig with from_yaml()"],
      ["annotator/client.py", "Claude API wrapper: async annotation with web search tool use"],
      ["annotator/runner.py", "Async batch processor with resumption, deduplication, and HF push"],
      ["annotator/aligner.py", "Fuzzy-match annotation spans to exact character positions in text"],
      ["inference/modal_backend.py", "ProbeServer: Modal class with /generate HTTP endpoint"],
      ["utils/model_utils.py", "load_model_and_tokenizer(): loads Llama with float16 and auto device map"],
    ],
    [3200, 6160],
  ),
  space(),
];

// ── 4. ANNOTATOR SERVICE ──────────────────────────────────────────────────────

const sec4 = [
  pageBreak(),
  h1("4. Annotator Service"),
  p("The annotator uses Claude with web search to verify factual claims in LLM completions. It pulls data from HuggingFace, annotates each completion, and pushes structured span labels back to HuggingFace Hub."),
  space(),

  h2("Pipeline Flow"),
  numbered("Pull a completions dataset from HuggingFace Hub (must have a conversation field)"),
  numbered("Extract the prompt and completion from the last two conversation turns"),
  numbered("Send to Claude API with a structured annotation prompt requesting entity-level fact verification"),
  numbered("Claude uses web search (up to 10 queries per completion) to verify claims"),
  numbered("Parse Claude\u2019s JSON response into structured AnnotatedSpan objects"),
  numbered("Fuzzy-match returned spans to exact character positions in the original text"),
  numbered("Save locally as JSONL (crash recovery) and push to HuggingFace Hub"),
  space(),

  h2("Annotation Client (client.py)"),
  p([
    r("The "), code("annotate_completion()"), r(" async function calls Claude with the "),
    code("web_search_20250305"), r(" tool enabled. It formats a structured prompt asking Claude to identify and verify all factual claims, then parses the response and aligns spans to the original text."),
  ]),
  space(60),
  table(
    ["Parameter", "Default", "Description"],
    [
      ["model_id", "claude-sonnet-4-20250514", "Claude model for annotation"],
      ["temperature", "0.0", "Deterministic output"],
      ["max_tokens", "8192", "Max response length"],
      ["web search max_uses", "10", "Max web search queries per completion"],
    ],
    [2600, 3000, 3760],
  ),
  space(),

  h2("Span Alignment (aligner.py)"),
  p("After Claude returns entity spans, they must be aligned to exact character positions in the original completion text. The aligner:"),
  bullet("Tries exact substring match first"),
  bullet("Falls back to fuzzy matching using difflib.SequenceMatcher (min_similarity=0.8)"),
  bullet("Uses a sliding window of the span length \u00B15 characters"),
  bullet("Tracks used positions to avoid overlapping matches"),
  bullet("Marks unmatched spans with label=None, index=None"),
  space(),

  h2("Batch Runner (runner.py)"),
  p("The batch runner handles processing entire datasets with resumption support:"),
  bullet([b("Deduplication: "), r("MD5 hash of completion text used to track processed items")]),
  bullet([b("Resumption: "), r("Loads processed keys from both local JSONL cache and HF Hub")]),
  bullet([b("Concurrency: "), r("asyncio.Semaphore limits parallel tasks (default: 10)")]),
  bullet([b("Output: "), r("Results saved to data/annotations/{run_id}.jsonl, then synced to HF Hub")]),
  space(),

  h2("CLI Usage"),
  ...codeBlock([
    "python scripts/run_annotation.py \\",
    "  --model_id claude-sonnet-4-20250514 \\",
    "  --hf_dataset_name \"obalcells/generations\" \\",
    "  --hf_dataset_subset \"Meta-Llama-3.1-8B-Instruct\" \\",
    "  --hf_dataset_split \"test\" \\",
    "  --output_hf_dataset_name \"your-org/annotations\" \\",
    "  --parallel --max_concurrent_tasks 10",
  ]),
  space(),
  table(
    ["Argument", "Default", "Description"],
    [
      ["--model_id", "claude-sonnet-4-20250514", "Claude model for annotation"],
      ["--hf_dataset_name", "(required)", "Input HuggingFace dataset"],
      ["--hf_dataset_subset", '""', "Dataset subset"],
      ["--hf_dataset_split", '"test"', "Dataset split to annotate"],
      ["--output_hf_dataset_name", "(required)", "Output dataset on HuggingFace"],
      ["--parallel", "True", "Enable parallel processing"],
      ["--max_concurrent_tasks", "10", "Concurrency limit"],
      ["--no_push", "False", "Skip pushing to HuggingFace Hub"],
    ],
    [3000, 2800, 3560],
  ),
  space(),
];

// ── 5. TRAINER SERVICE ────────────────────────────────────────────────────────

const sec5 = [
  pageBreak(),
  h1("5. Trainer Service"),
  p("The trainer loads a frozen Llama 3.1 8B model, hooks into a target layer, and trains a linear probe head to predict per-token hallucination probability from hidden states."),
  space(),

  h2("ValueHeadProbe (model.py)"),
  p("The core class. It registers a forward hook on a specified transformer layer, captures hidden states during each forward pass, and runs them through a single linear layer:"),
  space(60),
  ...codeBlock([
    "class ValueHeadProbe(nn.Module):",
    "    def __init__(self, model, layer_idx):",
    "        self.value_head = nn.Linear(hidden_size, 1)  # 4096 -> 1",
    "        target_layer = model.model.layers[layer_idx]",
    "        target_layer.register_forward_hook(self._hook_fn)",
    "",
    "    def forward(self, input_ids, attention_mask):",
    "        with torch.no_grad():",
    "            self.model(input_ids, attention_mask)  # frozen",
    "        logits = self.value_head(self._hidden_states).squeeze(-1)",
    "        return logits  # shape: (batch, seq_len)",
  ]),
  space(),
  p("Key design decisions:"),
  bullet("Model parameters are frozen; only the linear head is trained"),
  bullet("Weight initialization: normal(0, 0.01) with zero bias"),
  bullet("Hook captures output[0] from the target layer (handles tuple output)"),
  bullet([b("save(): "), r("Writes value_head.pt (state dict) and probe_config.json (layer_idx, hidden_size)")]),
  bullet([b("load(): "), r("Class method that creates probe, loads weights, and attaches to model")]),
  space(),

  h2("Training Loop (train.py)"),
  p("The training function:"),
  numbered("Loads model and tokenizer via load_model_and_tokenizer()"),
  numbered("Creates ValueHeadProbe on the specified layer"),
  numbered("Freezes all model params, unfreezes probe head params"),
  numbered("Creates TokenizedProbingDataset from HF datasets"),
  numbered("Runs training loop with AdamW optimizer and gradient clipping"),
  numbered("Evaluates periodically: computes AUROC and accuracy on held-out splits"),
  numbered("Saves probe weights and evaluation metrics to output_dir"),
  space(),

  h2("Loss Function"),
  p([
    b("Weighted binary cross-entropy"), r(" with label masking. Tokens labeled "),
    code("-100"), r(" are excluded from loss computation. Positive (hallucinated) and negative (supported) tokens have configurable weights to handle class imbalance."),
  ]),
  space(),

  h2("Dataset Handling (dataset.py)"),
  p([
    r("The "), code("TokenizedProbingDataset"), r(" class bridges annotated text data and per-token training labels:"),
  ]),
  numbered("Tokenizes the full prompt + completion using the model\u2019s tokenizer"),
  numbered("Finds the completion portion within the tokenized sequence"),
  numbered("For each annotated span, locates its token positions in the completion"),
  numbered("Assigns per-token labels (0.0 = supported, 1.0 = hallucinated, -100.0 = ignore)"),
  numbered("Assigns per-token weights based on pos_weight / neg_weight config"),
  space(),
  p("Labeling modes:"),
  bullet([code("last_span_token=False"), r(": labels all tokens in an annotated span (default)")]),
  bullet([code("last_span_token=True"), r(": labels only the last token in each span")]),
  bullet([code("default_ignore=True"), r(": unlabeled tokens get -100.0 (ignored in loss)")]),
  bullet([code("default_ignore=False"), r(": unlabeled tokens get 0.0 (treated as supported)")]),
  space(),
];

// ── 6. EXTRACTION PIPELINE ────────────────────────────────────────────────────

const sec6 = [
  pageBreak(),
  h1("6. Extraction Pipeline"),
  p("An alternative training path that decouples hidden state extraction from probe training. Extract activations once from multiple layers, then train probes per-layer without loading the model."),
  space(),

  h2("Step 1: Extract Activations (run_extraction.py)"),
  p("Runs on Modal (A10G GPU, 2-hour timeout):"),
  numbered("Loads the model and registers forward hooks on all target layers (e.g. [12, 16, 20, 24])"),
  numbered("Processes each annotated sample: tokenizes, runs forward pass, captures hidden states from all hooked layers"),
  numbered("Saves per-sample .pt files containing hidden states, labels, weights, and attention mask for each layer"),
  numbered("Writes metadata.json with model info, layer list, hidden size, and split counts"),
  numbered("All output saved to the probe-activations Modal Volume"),
  space(),

  h2("File Structure on Volume"),
  ...codeBlock([
    "/vol/activations/{run_id}/",
    "  metadata.json",
    "  train/",
    "    0000.pt    # {hidden_states_12, hidden_states_16, ..., labels, weights, attention_mask}",
    "    0001.pt",
    "    ...",
    "  test/",
    "    0000.pt",
    "    ...",
  ]),
  space(),

  h2("Step 2: Train on Extractions (run_probe_training.py)"),
  p([
    r("Runs on Modal (T4 GPU \u2014 smaller since no base model is loaded). Trains a standalone "),
    code("nn.Linear(hidden_size, 1)"), r(" on pre-extracted hidden states:"),
  ]),
  bullet([r("Loads "), code("ActivationDataset"), r(" from .pt files for the specified layer")]),
  bullet("Same loss function as integrated training: weighted BCE with -100 masking"),
  bullet("Evaluates with AUROC and accuracy on all non-train splits"),
  bullet([b("Output: "), r("Saved to Modal Volume at {run_id}/probes/layer_{N}/")]),
  space(),

  h2("Extraction Configuration"),
  ...codeBlock([
    "# configs/extraction_config.yaml",
    "model_name: \"meta-llama/Llama-3.1-8B-Instruct\"",
    "layers: [12, 16, 20, 24]",
    "max_length: 1536",
    "datasets:",
    "  - hf_repo: \"obalcells/longfact-annotations\"",
    "    subset: \"Meta-Llama-3.1-8B-Instruct\"",
    "    splits: [\"train\", \"test\"]",
    "    pos_weight: 10.0",
    "    neg_weight: 10.0",
  ]),
  space(),

  h2("CLI Usage"),
  ...codeBlock([
    "# Extract activations from Llama on Modal",
    "python scripts/run_extraction.py --config configs/extraction_config.yaml",
    "",
    "# Train probe on extracted activations for a specific layer",
    "python scripts/run_probe_training.py --run_id 20260330_143000 --layer 16",
    "",
    "# Train probes for all extracted layers",
    "for layer in 12 16 20 24; do",
    "  python scripts/run_probe_training.py --run_id $RUN_ID --layer $layer",
    "done",
  ]),
  space(),
];

// ── 7. INFERENCE SERVICE ──────────────────────────────────────────────────────

const sec7 = [
  pageBreak(),
  h1("7. Inference Service"),
  p("Serves the trained probe on Modal. Generates text token-by-token and scores each token for hallucination probability in real time."),
  space(),

  h2("ProbeServer (modal_backend.py)"),
  p("A Modal class that loads the model and probe at container startup, then exposes generation via an HTTP POST endpoint:"),
  bullet("Loads Llama 3.1 8B + trained ValueHeadProbe from Modal Volume"),
  bullet([r("Probe path configured via "), code("PROBE_RUN_ID"), r(" and "), code("PROBE_LAYER"), r(" environment variables")]),
  bullet([r("Falls back to "), code("/root/probe_weights"), r(" if env vars are not set")]),
  bullet([r("Calls "), code("volume.reload()"), r(" on startup to pick up latest weights")]),
  space(),

  h2("HTTP API"),
  p([b("POST /generate")]),
  space(60),
  p([b("Request body:")]),
  ...codeBlock([
    "{",
    '  "prompt": "Tell me about quantum computing",',
    '  "max_tokens": 512,',
    '  "temperature": 0.7',
    "}",
  ]),
  space(60),
  p([b("Response:")]),
  ...codeBlock([
    "{",
    '  "tokens": [',
    '    {"token": "Quantum", "prob": 0.03},',
    '    {"token": " computing", "prob": 0.02},',
    '    {"token": " 1965", "prob": 0.82}',
    "  ],",
    '  "stats": {',
    '    "total_tokens": 247,',
    '    "flagged_count": 12,',
    '    "flagged_pct": 0.0486,',
    '    "avg_prob": 0.08',
    "  }",
    "}",
  ]),
  space(),

  h2("Streamlit Frontend (app/)"),
  p("Interactive web UI for testing the probe:"),
  bullet([b("Sidebar controls: "), r("max_tokens (64\u2013512), temperature (0\u20131.5), hallucination threshold (0\u20131)")]),
  bullet("Text area for prompt input with example text"),
  bullet("Submit button triggers POST to Modal backend"),
  bullet("Color-coded token display with hover tooltips showing exact probability"),
  space(),
  p("Token coloring thresholds:"),
  table(
    ["Probability", "Color", "Meaning"],
    [
      ["< 0.3", "Green (#2ecc71)", "Likely factual"],
      ["0.3 \u2013 0.6", "Orange (#f39c12)", "Uncertain"],
      ["> 0.6", "Red (#e74c3c)", "Likely hallucinated"],
    ],
    [2400, 3480, 3480],
  ),
  space(),

  h2("Deployment"),
  ...codeBlock([
    "# Set probe location via Modal secret:",
    "modal secret create probe-config \\",
    "  PROBE_RUN_ID=20260330_143000 \\",
    "  PROBE_LAYER=16",
    "",
    "# Deploy backend:",
    "modal deploy inference/modal_backend.py",
    "",
    "# Run frontend:",
    "streamlit run app/streamlit_app.py",
  ]),
  space(),
];

// ── 8. DATA TYPES & CONFIGURATION ────────────────────────────────────────────

const sec8 = [
  pageBreak(),
  h1("8. Data Types & Configuration"),

  h2("Core Data Types (trainer/types.py)"),
  ...codeBlock([
    "@dataclass",
    "class AnnotatedSpan:",
    "    span: str         # The text of the entity",
    "    label: float      # 0.0 = supported, 1.0 = hallucinated, -100.0 = ignore",
    "    index: int        # Character position in completion",
    "",
    "@dataclass",
    "class ProbingItem:",
    "    prompt: str",
    "    completion: str",
    "    spans: list[AnnotatedSpan]",
  ]),
  space(),

  h2("Annotator Data Models (annotator/models.py)"),
  p([r("Pydantic models used by the annotation service. Note that "), code("annotator.AnnotatedSpan"),
    r(" has additional fields compared to "), code("trainer.AnnotatedSpan"), r(":")]),
  table(
    ["Field", "Type", "Description"],
    [
      ["span", "str", "Text of the entity span"],
      ["index", "int | None", "Character position in completion"],
      ["label", "str | None", 'Supported / Not Supported / Insufficient Information'],
      ["reasoning", "str", "Claude\u2019s explanation for the label"],
    ],
    [2200, 2200, 4960],
  ),
  space(),

  h2("Label Mapping"),
  table(
    ["Annotation Label", "Numeric Label", "Meaning"],
    [
      ["Supported / S", "0.0", "Token is factually correct"],
      ["Not Supported / NS", "1.0", "Token is hallucinated"],
      ["Insufficient Information", "1.0", "Treated as hallucinated for training"],
      ["N/A / None", "-100.0", "Ignored during loss computation"],
    ],
    [3200, 2200, 3960],
  ),
  space(),

  h2("Training Configuration (trainer/config.py)"),
  p([r("All configs are dataclasses with "), code("from_yaml()"), r(" classmethods for YAML deserialization.")]),
  space(60),
  p([b("ProbeConfig:")]),
  table(
    ["Field", "Default", "Description"],
    [
      ["model_name", "Llama-3.1-8B-Instruct", "HuggingFace model ID"],
      ["layer", "16", "Transformer layer to hook (0-indexed)"],
      ["probe_path", '""', "Path to saved probe weights"],
      ["hf_repo_id", '""', "HF repo for probe weights"],
      ["threshold", "0.5", "Hallucination decision threshold"],
    ],
    [2600, 3000, 3760],
  ),
  space(60),
  p([b("TrainingConfig:")]),
  table(
    ["Field", "Default", "Description"],
    [
      ["per_device_train_batch_size", "4", "Training batch size"],
      ["per_device_eval_batch_size", "4", "Evaluation batch size"],
      ["probe_head_lr", "1e-3", "Learning rate for probe head"],
      ["max_steps", "1000", "Total training steps"],
      ["eval_steps", "100", "Steps between evaluations"],
      ["logging_steps", "10", "Steps between log output"],
      ["max_grad_norm", "1.0", "Gradient clipping threshold"],
      ["output_dir", '"data/probes/..."', "Where to save probe and metrics"],
      ["wandb_project", '"hallucination-probes"', "W&B project name (optional)"],
    ],
    [3000, 2600, 3760],
  ),
  space(60),
  p([b("DatasetConfig:")]),
  table(
    ["Field", "Default", "Description"],
    [
      ["hf_repo", "(required)", "HuggingFace dataset repository"],
      ["subset", '""', "Dataset subset"],
      ["split", '"train"', "Dataset split"],
      ["max_length", "1536", "Max token sequence length"],
      ["pos_weight", "1.0", "Loss weight for hallucinated tokens"],
      ["neg_weight", "1.0", "Loss weight for supported tokens"],
      ["default_ignore", "True", "Whether unlabeled tokens are -100.0"],
      ["last_span_token", "False", "Label only last token in each span"],
    ],
    [2600, 2200, 4560],
  ),
  space(60),
  p([b("ExtractionConfig:")]),
  table(
    ["Field", "Default", "Description"],
    [
      ["model_name", "Llama-3.1-8B-Instruct", "Model to extract from"],
      ["layers", "[12, 16, 20, 24]", "Layers to extract hidden states from"],
      ["max_length", "1536", "Max token sequence length"],
    ],
    [2600, 3000, 3760],
  ),
  space(),
];

// ── 9. SHARED UTILITIES ───────────────────────────────────────────────────────

const sec9 = [
  pageBreak(),
  h1("9. Shared Utilities"),
  p("The utils/ module provides shared functionality used across all services."),
  space(),

  h2("Model Loading (model_utils.py)"),
  p([code("load_model_and_tokenizer(model_name)"), r(" loads a HuggingFace model with:")]),
  bullet("torch.float16 dtype for memory efficiency"),
  bullet([code('device_map="auto"'), r(" for automatic GPU/CPU placement")]),
  bullet("Sets pad_token to eos_token if not defined"),
  bullet("Sets model to eval mode"),
  bullet("Returns (model, tokenizer) tuple"),
  space(),
  p("Additional utilities:"),
  bullet([code("get_model_layers(model)"), r(" \u2014 returns "), code("model.model.layers"), r(" (LLaMA architecture)")]),
  bullet([code("get_model_hidden_size(model)"), r(" \u2014 returns "), code("model.config.hidden_size")]),
  space(),

  h2("File I/O (file_utils.py)"),
  table(
    ["Function", "Description"],
    [
      ["save_jsonl(item, path, append)", "Saves a single dict as one line to JSONL (append or write mode)"],
      ["load_jsonl(path)", "Loads all lines from JSONL, returns list[dict]"],
      ["save_json(data, path)", "Saves data as formatted JSON with indent=2"],
      ["load_yaml(path)", "Loads YAML file using yaml.safe_load()"],
    ],
    [3600, 5760],
  ),
  space(),

  h2("String Matching (string_utils.py)"),
  p([code("try_matching_span_in_text(span, text, cur_idx, min_similarity)"), r(":")]),
  bullet("Tries exact substring match from cur_idx forward"),
  bullet("Falls back to fuzzy matching with sliding window (\u00B15 chars around span length)"),
  bullet("Uses difflib.SequenceMatcher for case-insensitive similarity comparison"),
  bullet("Default min_similarity: 0.6"),
  bullet("Returns (matched_text, start_index) or (None, None)"),
  space(),

  h2("Parsing (parsing.py)"),
  bullet([code("validate_dicts_to_pydantic(items, model_class, skip_invalid)"), r(" \u2014 validates list[dict] against Pydantic model")]),
  bullet([code("parse_and_validate_json(text)"), r(" \u2014 extracts JSON from markdown code fences, parses to list[dict]")]),
  space(),

  h2("Hooks (hooks.py)"),
  bullet([code("add_hooks(module, hook_fn)"), r(" \u2014 registers a forward hook on a module, returns list of handles")]),
  space(),
];

// ── 10. HUGGINGFACE DATASETS ──────────────────────────────────────────────────

const sec10 = [
  pageBreak(),
  h1("10. HuggingFace Datasets"),
  p("The project uses HuggingFace Hub as its primary data layer. Pre-annotated datasets allow skipping the generation and annotation steps entirely."),
  space(),

  h2("Supported Datasets"),
  table(
    ["Dataset", "Contents", "Use"],
    [
      ["obalcells/longfact-augmented-prompts", "Prompts for long-form factual generation", "Input to generation"],
      ["obalcells/longfact-annotations", "Completions with token-level span labels", "Training (skip steps 1\u20132)"],
      ["obalcells/longfact-augmented-annotations", "Extended annotation dataset", "Training"],
      ["obalcells/healthbench-annotations", "Medical text annotations", "Evaluation"],
      ["obalcells/triviaqa-balanced", "Short-form QA with labels", "Training / evaluation"],
    ],
    [3400, 3400, 2560],
  ),
  space(),

  h2("Dataset Format"),
  p("All annotation datasets share this structure:"),
  ...codeBlock([
    "{",
    '  "conversation": [',
    '    {"role": "user", "content": "Tell me about Einstein"},',
    '    {"role": "assistant", "content": "Einstein was born in..."}',
    "  ],",
    '  "annotations": [',
    '    {"span": "1879", "index": 42, "label": "Supported",',
    '     "reasoning": "Confirmed via web search"},',
    '    {"span": "Munich", "index": 50, "label": "Not Supported",',
    '     "reasoning": "Born in Ulm, not Munich"}',
    "  ]",
    "}",
  ]),
  space(),

  h2("Dataset Converters"),
  p([r("The "), code("dataset_converters.py"), r(" module auto-selects the right converter based on dataset name:")]),
  table(
    ["Function", "Datasets", "Behavior"],
    [
      ["prepare_longform_dataset()", "LongFact, LongFact++, HealthBench", "Extracts prompt/completion from conversation, maps annotation spans with positional indices"],
      ["prepare_triviaqa()", "TriviaQA balanced", "Uses question field as prompt, gt_completion field as completion, labels the exact_answer substring"],
    ],
    [3000, 2800, 3560],
  ),
  space(),
  p([r("Selection logic in "), code("get_prepare_function(hf_repo, subset)"), r(": uses "), code("prepare_triviaqa"), r(" if the repo/subset name contains \u201CtriviaQA\u201D, otherwise defaults to "), code("prepare_longform_dataset"), r(".")]),
  space(),
];

// ── 11. SETUP & USAGE ─────────────────────────────────────────────────────────

const sec11 = [
  pageBreak(),
  h1("11. Setup & Usage"),

  h2("Prerequisites"),
  table(
    ["Requirement", "Purpose"],
    [
      ["Python 3.10+", "Runtime"],
      ["Anthropic API key", "Claude annotation with web search"],
      ["HuggingFace token (read)", "Download Llama 3.1 8B (gated model)"],
      ["HuggingFace token (write)", "Push annotated datasets to Hub"],
      ["Modal account", "GPU compute for generation, extraction, training, inference"],
      ["W&B account (optional)", "Experiment tracking"],
    ],
    [3400, 5960],
  ),
  space(),

  h2("Installation"),
  ...codeBlock([
    "git clone <repo>",
    "cd linear-probes",
    "pip install -e .",
    "",
    "# With dev and training extras:",
    "pip install -e \".[dev,train]\"",
  ]),
  space(),

  h2("Environment Variables"),
  ...codeBlock([
    "# .env",
    "ANTHROPIC_API_KEY=sk-ant-...",
    "HF_TOKEN=hf_...           # Read access for gated models",
    "HF_WRITE_TOKEN=hf_...     # Write access for pushing datasets",
    "WANDB_API_KEY=...          # Optional: experiment tracking",
  ]),
  space(),

  h2("Modal Setup"),
  ...codeBlock([
    "modal token set",
    "modal secret create huggingface-secret HF_TOKEN=hf_...",
  ]),
  space(),

  h2("Quick Start (Using Pre-Annotated Data)"),
  p("Skip generation and annotation by using existing annotated datasets:"),
  ...codeBlock([
    "# 1. Train the probe",
    "python scripts/run_training.py --config configs/train_config.yaml",
    "",
    "# 2. Deploy inference backend",
    "modal deploy inference/modal_backend.py",
    "",
    "# 3. Run the frontend",
    "streamlit run app/streamlit_app.py",
  ]),
  space(),

  h2("Full Pipeline"),
  ...codeBlock([
    "# 1. Generate completions on Modal",
    "python scripts/run_generation.py \\",
    "  --model_name meta-llama/Llama-3.1-8B-Instruct \\",
    "  --hf_prompt_dataset \"obalcells/longfact-augmented-prompts\" \\",
    "  --output_hf_dataset_name \"your-org/generations\"",
    "",
    "# 2. Annotate with Claude",
    "python scripts/run_annotation.py \\",
    "  --hf_dataset_name \"your-org/generations\" \\",
    "  --output_hf_dataset_name \"your-org/annotations\"",
    "",
    "# 3. Train probe",
    "python scripts/run_training.py --config configs/train_config.yaml",
    "",
    "# 4. Deploy and serve",
    "modal deploy inference/modal_backend.py",
    "streamlit run app/streamlit_app.py",
  ]),
  space(),

  h2("Extraction Pipeline Alternative"),
  ...codeBlock([
    "# 3b. Extract activations (instead of 3a integrated training)",
    "python scripts/run_extraction.py --config configs/extraction_config.yaml",
    "",
    "# 3c. Train probes on extracted activations",
    "python scripts/run_probe_training.py --run_id <RUN_ID> --layer 16",
  ]),
  space(),

  h2("CLI Reference"),
  table(
    ["Script", "Key Arguments", "Description"],
    [
      ["run_generation.py", "--model_name, --hf_prompt_dataset, --output_hf_dataset_name, --max_tokens, --temperature, --batch_size", "Generate completions on Modal GPU"],
      ["run_annotation.py", "--model_id, --hf_dataset_name, --output_hf_dataset_name, --parallel, --max_concurrent_tasks", "Annotate completions with Claude"],
      ["run_training.py", "--config", "Integrated probe training"],
      ["run_extraction.py", "--config", "Extract activations to Modal Volume"],
      ["run_probe_training.py", "--run_id, --layer, --lr, --batch_size, --max_steps", "Train probe on pre-extracted activations"],
    ],
    [2400, 4200, 2760],
  ),
  space(),
];

// ── 12. DEPENDENCIES ──────────────────────────────────────────────────────────

const sec12 = [
  pageBreak(),
  h1("12. Dependencies"),

  h2("Core Dependencies"),
  table(
    ["Package", "Version", "Purpose"],
    [
      ["torch", ">=2.0", "Model loading, forward hooks, training loop, tensor operations"],
      ["transformers", ">=4.40", "HuggingFace model and tokenizer loading"],
      ["datasets", "latest", "HuggingFace dataset loading, versioning, and Hub push"],
      ["anthropic", ">=0.40.0", "Claude API client for annotation with web search"],
      ["modal", "latest", "Serverless GPU compute for generation, extraction, training, inference"],
      ["pydantic", ">=2.0", "Data validation for annotation models"],
      ["pyyaml", "latest", "YAML configuration file parsing"],
      ["scikit-learn", "latest", "AUROC computation in evaluation"],
      ["tqdm", "latest", "Progress bars during training and extraction"],
      ["python-dotenv", "latest", "Environment variable loading from .env file"],
      ["streamlit", ">=1.30", "Interactive frontend for probe demo"],
      ["requests", "latest", "HTTP client for backend communication"],
    ],
    [2200, 1600, 5560],
  ),
  space(),

  h2("Optional Dependencies"),
  table(
    ["Install Group", "Packages", "Purpose"],
    [
      ["dev", "pytest, pytest-asyncio", "Testing framework with async support"],
      ["train", "wandb, vllm", "Experiment tracking and fast inference"],
    ],
    [2200, 3000, 4160],
  ),
  space(),
];

// ── ASSEMBLE DOCUMENT ─────────────────────────────────────────────────────────

const doc = new Document({
  styles: {
    default: { document: { run: { font: "Arial", size: 22, color: C.dark } } },
    paragraphStyles: [
      {
        id: "Heading1", name: "Heading 1", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { size: 36, bold: true, font: "Arial", color: C.primary },
        paragraph: { spacing: { before: 360, after: 200 }, outlineLevel: 0 },
      },
      {
        id: "Heading2", name: "Heading 2", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { size: 28, bold: true, font: "Arial", color: C.secondary },
        paragraph: { spacing: { before: 240, after: 160 }, outlineLevel: 1 },
      },
      {
        id: "Heading3", name: "Heading 3", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { size: 24, bold: true, font: "Arial", color: "404040" },
        paragraph: { spacing: { before: 200, after: 120 }, outlineLevel: 2 },
      },
    ],
  },
  numbering: {
    config: [
      {
        reference: "bullets",
        levels: [{
          level: 0, format: LevelFormat.BULLET, text: "\u2022", alignment: AlignmentType.LEFT,
          style: { paragraph: { indent: { left: 720, hanging: 360 } } },
        }],
      },
      {
        reference: "numbers",
        levels: [{
          level: 0, format: LevelFormat.DECIMAL, text: "%1.", alignment: AlignmentType.LEFT,
          style: { paragraph: { indent: { left: 720, hanging: 360 } } },
        }],
      },
    ],
  },
  sections: [{
    properties: {
      page: {
        size: { width: PAGE_WIDTH, height: 15840 },
        margin: MARGINS,
      },
    },
    headers: {
      default: new Header({
        children: [new Paragraph({
          alignment: AlignmentType.RIGHT,
          children: [new TextRun({ text: "Hallucination Probes \u2014 Technical Documentation", size: 16, color: C.gray, font: "Arial" })],
        })],
      }),
    },
    footers: {
      default: new Footer({
        children: [new Paragraph({
          alignment: AlignmentType.CENTER,
          children: [
            new TextRun({ text: "Page ", size: 16, color: C.gray, font: "Arial" }),
            new TextRun({ children: [PageNumber.CURRENT], size: 16, color: C.gray, font: "Arial" }),
          ],
        })],
      }),
    },
    children: [
      ...titlePage,
      ...toc,
      ...sec1,
      ...sec2,
      ...sec3,
      ...sec4,
      ...sec5,
      ...sec6,
      ...sec7,
      ...sec8,
      ...sec9,
      ...sec10,
      ...sec11,
      ...sec12,
    ],
  }],
});

const outPath = "/Users/matildaglynn/Documents/projects/linear probes/docs/documentation.docx";
Packer.toBuffer(doc).then((buffer) => {
  fs.writeFileSync(outPath, buffer);
  console.log(`Written to ${outPath} (${(buffer.length / 1024).toFixed(1)} KB)`);
});
