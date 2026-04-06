"""Modal backend for serving Qwen 2.5 7B + LoRA hallucination probe."""

import os
import sys
import time
from pathlib import Path

import modal

app = modal.App("hallucination-probe-qwen7b")

model_cache = modal.Volume.from_name("model-cache-qwen7b", create_if_missing=True)
MODEL_CACHE_PATH = "/vol/model-cache"

project_root = Path(__file__).resolve().parent.parent

image = (
    modal.Image.debian_slim(python_version="3.10")
    .pip_install(
        "torch>=2.0",
        "transformers>=4.40",
        "accelerate",
        "safetensors",
        "scikit-learn",
        "pydantic>=2.0",
        "pyyaml",
        "peft>=0.7.0",
        "huggingface_hub",
        "fastapi[standard]",
    )
    .add_local_dir(str(project_root / "trainer"), remote_path="/root/project/trainer")
    .add_local_dir(str(project_root / "utils"), remote_path="/root/project/utils")
    .add_local_dir(str(project_root / "inference"), remote_path="/root/project/inference")
)

MODEL_NAME = "Qwen/Qwen2.5-7B-Instruct"
PROBE_REPO = "obalcells/hallucination-probes"
PROBE_VARIANT = "qwen2_5_7b_lora_lambda_kl_0_05"
PROBE_THRESHOLD = 0.5


@app.cls(
    image=image,
    gpu="A10G",
    secrets=[modal.Secret.from_name("huggingface-secret")],
    volumes={MODEL_CACHE_PATH: model_cache},
    startup_timeout=900,
    timeout=300,
)
class ProbeServer:
    @modal.enter()
    def load_model(self):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        os.environ["HF_HOME"] = MODEL_CACHE_PATH

        sys.path.insert(0, "/root/project")
        from inference.probe_loader import load_lora_probe_from_hub

        self.tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        # Qwen 7B fits in FP16 on A10G (~15GB) — no quantization needed
        self.model = AutoModelForCausalLM.from_pretrained(
            MODEL_NAME,
            torch_dtype=torch.float16,
            device_map="auto",
        )
        self.model.eval()

        self.probe = load_lora_probe_from_hub(
            self.model,
            repo_id=PROBE_REPO,
            variant=PROBE_VARIANT,
        )
        self.model = self.probe.model
        self.device = next(self.model.parameters()).device

        model_cache.commit()

    def generate_with_probe(
        self,
        prompt: str,
        max_tokens: int = 256,
        temperature: float = 0.7,
    ) -> dict:
        """Generate text, then score all tokens with the probe in a single pass."""
        import torch

        conversation = [{"role": "user", "content": prompt}]
        input_text = self.tokenizer.apply_chat_template(
            conversation, tokenize=False, add_generation_prompt=True
        )
        inputs = self.tokenizer(input_text, return_tensors="pt").to(self.device)
        prompt_len = inputs["input_ids"].shape[1]

        gen_start = time.time()
        with torch.no_grad():
            output_ids = self.model.generate(
                **inputs,
                max_new_tokens=max_tokens,
                temperature=temperature if temperature > 0 else None,
                do_sample=temperature > 0,
                pad_token_id=self.tokenizer.eos_token_id,
            )
        gen_ms = (time.time() - gen_start) * 1000

        probe_start = time.time()
        with torch.no_grad():
            self.model(output_ids)
            hidden_states = self.probe._hidden_states
            logits = self.probe.value_head(hidden_states).squeeze(-1)
            probs = torch.sigmoid(logits)[0]
        probe_ms = (time.time() - probe_start) * 1000

        gen_token_ids = output_ids[0, prompt_len:]
        gen_probs = probs[prompt_len:]

        results = []
        for token_id, prob in zip(gen_token_ids, gen_probs):
            if token_id.item() == self.tokenizer.eos_token_id:
                break
            token_text = self.tokenizer.decode(token_id.item(), skip_special_tokens=False)
            results.append({"token": token_text, "prob": round(prob.item(), 4)})

        return {
            "tokens": results,
            "timing": {
                "generation_ms": round(gen_ms, 1),
                "probe_ms": round(probe_ms, 1),
            },
        }

    @modal.fastapi_endpoint(method="POST")
    def generate(self, request: dict):
        """HTTP endpoint for text generation with probe scores."""
        prompt = request.get("prompt", "")
        max_tokens = min(max(int(request.get("max_tokens", 256)), 1), 2048)
        temperature = max(float(request.get("temperature", 0.7)), 0.0)

        result = self.generate_with_probe(prompt, max_tokens, temperature)
        tokens = result["tokens"]
        timing = result["timing"]

        total = len(tokens)
        flagged = sum(1 for t in tokens if t["prob"] >= PROBE_THRESHOLD)
        avg_prob = sum(t["prob"] for t in tokens) / total if total > 0 else 0.0

        return {
            "tokens": tokens,
            "stats": {
                "total_tokens": total,
                "flagged_count": flagged,
                "flagged_pct": round(flagged / total, 4) if total > 0 else 0.0,
                "avg_prob": round(avg_prob, 4),
            },
            "timing": timing,
        }
