"""Generate completions from a HuggingFace prompt dataset using a model on Modal."""

import argparse
import os

import modal
from datasets import Dataset, load_dataset
from dotenv import load_dotenv
from tqdm import tqdm

load_dotenv()
modal.enable_output()

app = modal.App("completion-generator")

image = (
    modal.Image.debian_slim(python_version="3.10")
    .pip_install("torch>=2.0", "transformers>=4.40", "accelerate", "safetensors")
)


@app.function(
    image=image,
    gpu="A10G",
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=3600,
)
def generate_completions(
    prompts: list[str],
    model_name: str,
    max_tokens: int = 1024,
    temperature: float = 0.7,
) -> list[str]:
    """Generate completions for a batch of prompts."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_name, torch_dtype=torch.float16, device_map="auto"
    )
    model.eval()

    completions = []
    for prompt in prompts:
        messages = [{"role": "user", "content": prompt}]
        input_text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        input_ids = tokenizer.encode(input_text, return_tensors="pt").to(model.device)

        with torch.no_grad():
            output = model.generate(
                input_ids,
                max_new_tokens=max_tokens,
                temperature=temperature,
                do_sample=temperature > 0,
                pad_token_id=tokenizer.pad_token_id,
            )

        new_tokens = output[0][input_ids.shape[1] :]
        completion = tokenizer.decode(new_tokens, skip_special_tokens=True)
        completions.append(completion)

    return completions


def main():
    parser = argparse.ArgumentParser(description="Generate completions from HF prompts")
    parser.add_argument("--model_name", default="meta-llama/Llama-3.1-8B-Instruct")
    parser.add_argument("--hf_prompt_dataset", required=True)
    parser.add_argument("--hf_prompt_subset", default=None)
    parser.add_argument("--hf_prompt_split", default="test")
    parser.add_argument("--prompt_field", default="prompt")
    parser.add_argument("--output_hf_dataset_name", required=True)
    parser.add_argument("--output_hf_dataset_subset", default="")
    parser.add_argument("--max_tokens", type=int, default=1024)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--batch_size", type=int, default=8)
    args = parser.parse_args()

    ds = load_dataset(args.hf_prompt_dataset, args.hf_prompt_subset, split=args.hf_prompt_split)
    prompts = [row[args.prompt_field] for row in ds]
    print(f"Loaded {len(prompts)} prompts")

    all_conversations = []
    with app.run():
        for i in tqdm(range(0, len(prompts), args.batch_size), desc="Generating"):
            batch = prompts[i : i + args.batch_size]
            completions = generate_completions.remote(
                batch, args.model_name, args.max_tokens, args.temperature
            )
            for prompt, completion in zip(batch, completions):
                all_conversations.append({
                    "conversation": [
                        {"role": "user", "content": prompt},
                        {"role": "assistant", "content": completion},
                    ]
                })

    output_ds = Dataset.from_list(all_conversations)
    output_ds.push_to_hub(
        args.output_hf_dataset_name,
        args.output_hf_dataset_subset,
        split=args.hf_prompt_split,
        token=os.environ.get("HF_WRITE_TOKEN"),
    )
    print(f"Pushed {len(all_conversations)} completions to {args.output_hf_dataset_name}")


if __name__ == "__main__":
    main()
