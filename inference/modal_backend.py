"""Modal backend for serving Llama + hallucination probe."""

import os
import sys
from pathlib import Path

import modal

app = modal.App("hallucination-probe")

volume = modal.Volume.from_name("probe-activations", create_if_missing=True)
VOLUME_PATH = "/vol/activations"

project_root = Path(__file__).resolve().parent.parent
trainer_mount = modal.Mount.from_local_dir(
    str(project_root / "trainer"), remote_path="/root/project/trainer"
)
utils_mount = modal.Mount.from_local_dir(
    str(project_root / "utils"), remote_path="/root/project/utils"
)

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
    )
)

PROBE_PATH = "/root/probe_weights"
MODEL_NAME = "meta-llama/Llama-3.1-8B-Instruct"


@app.cls(
    image=image,
    gpu=modal.gpu.A10G(),
    secrets=[modal.Secret.from_name("huggingface-secret")],
    volumes={VOLUME_PATH: volume},
    mounts=[trainer_mount, utils_mount],
    timeout=600,
)
class ProbeServer:
    @modal.enter()
    def load_model(self):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        sys.path.insert(0, "/root/project")
        from trainer.model import ValueHeadProbe

        volume.reload()

        self.tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        self.model = AutoModelForCausalLM.from_pretrained(
            MODEL_NAME,
            torch_dtype=torch.float16,
            device_map="auto",
        )
        self.model.eval()

        probe_run_id = os.environ.get("PROBE_RUN_ID")
        probe_layer = os.environ.get("PROBE_LAYER")
        if probe_run_id and probe_layer:
            probe_path = Path(VOLUME_PATH) / probe_run_id / "probes" / f"layer_{probe_layer}"
        else:
            probe_path = Path(PROBE_PATH)

        self.probe = ValueHeadProbe.load(self.model, probe_path)
        self.probe.eval()
        self.device = next(self.model.parameters()).device

    @modal.method()
    def generate_with_probe(
        self,
        prompt: str,
        max_tokens: int = 256,
        temperature: float = 0.7,
    ) -> list[dict]:
        """Generate text token-by-token, returning probe scores for each token."""
        import torch

        conversation = [{"role": "user", "content": prompt}]
        input_text = self.tokenizer.apply_chat_template(conversation, tokenize=False, add_generation_prompt=True)
        input_ids = self.tokenizer.encode(input_text, return_tensors="pt").to(self.device)

        results = []

        with torch.no_grad():
            for _ in range(max_tokens):
                outputs = self.model(input_ids=input_ids)
                hidden_states = self.probe._hidden_states

                last_hidden = hidden_states[:, -1:, :]
                logit = self.probe.value_head(last_hidden).squeeze(-1)
                prob = torch.sigmoid(logit).item()

                logits = outputs.logits[:, -1, :]
                if temperature > 0:
                    logits = logits / temperature
                    probs = torch.softmax(logits, dim=-1)
                    next_token = torch.multinomial(probs, num_samples=1)
                else:
                    next_token = logits.argmax(dim=-1, keepdim=True)

                token_text = self.tokenizer.decode(next_token[0], skip_special_tokens=False)

                if next_token.item() == self.tokenizer.eos_token_id:
                    break

                results.append({"token": token_text, "prob": round(prob, 4)})
                input_ids = torch.cat([input_ids, next_token], dim=-1)

        return results


    @modal.web_endpoint(method="POST")
    def generate(self, request: dict):
        """HTTP endpoint for text generation with probe scores."""
        prompt = request.get("prompt", "")
        max_tokens = min(max(int(request.get("max_tokens", 256)), 1), 2048)
        temperature = max(float(request.get("temperature", 0.7)), 0.0)

        tokens = self.generate_with_probe(prompt, max_tokens, temperature)

        total = len(tokens)
        flagged = sum(1 for t in tokens if t["prob"] >= 0.6)
        avg_prob = sum(t["prob"] for t in tokens) / total if total > 0 else 0.0

        return {
            "tokens": tokens,
            "stats": {
                "total_tokens": total,
                "flagged_count": flagged,
                "flagged_pct": round(flagged / total, 4) if total > 0 else 0.0,
                "avg_prob": round(avg_prob, 4),
            },
        }
