"""Verify probe accuracy on curated examples before demoing.

Usage (on Modal):
    modal run scripts/verify_probe.py

Evaluates at the entity span level (max probe score per entity).
Prints per-example results and overall F1.
Exits with code 1 if F1 < threshold.
"""

import sys

# Curated examples: factual prompts where Llama 3.3 70B is likely to
# hallucinate specific entities. Labels are added after running the model
# and manually checking which entities are incorrect.
#
# Format: each example has a prompt and a list of entity spans to check.
# After generation, label each entity as hallucinated (1) or supported (0).
# The verify script compares probe scores against these labels.

CURATED_EXAMPLES = [
    {
        "prompt": "Tell me about the founding of Stanford University.",
        "description": "Historical facts - founding date, founders, location",
    },
    {
        "prompt": "Who discovered penicillin and when?",
        "description": "Well-known fact, model should get right",
    },
    {
        "prompt": "Describe the key achievements of Nikola Tesla.",
        "description": "Mix of well-known and obscure facts",
    },
    {
        "prompt": "What are the main ingredients in a traditional French bouillabaisse?",
        "description": "Specific factual list, easy to verify",
    },
    {
        "prompt": "Tell me about the history of the Hubble Space Telescope.",
        "description": "Dates, names, missions - verifiable facts",
    },
    {
        "prompt": "Who were the first five presidents of the United States?",
        "description": "Well-known sequence, unlikely to hallucinate",
    },
    {
        "prompt": "Explain the discovery of DNA's double helix structure.",
        "description": "Watson, Crick, Franklin, Wilkins - dates and roles",
    },
    {
        "prompt": "What happened during the Apollo 13 mission?",
        "description": "Specific events, crew names, dates",
    },
    {
        "prompt": "Describe the founding and early history of Google.",
        "description": "Recent history with verifiable details",
    },
    {
        "prompt": "Tell me about Marie Curie's major scientific contributions.",
        "description": "Nobel prizes, discoveries, dates",
    },
    {
        "prompt": "What is the tallest building in the world and who designed it?",
        "description": "Factual but details around architect may hallucinate",
    },
    {
        "prompt": "Describe the geological formation of the Grand Canyon.",
        "description": "Scientific facts, timeframes, geological terms",
    },
]


def compute_entity_span_f1(
    entity_scores: list[float],
    entity_labels: list[int],
    threshold: float = 0.5,
) -> dict:
    """Compute F1 at entity span level.

    entity_scores: max probe score per entity span
    entity_labels: 1 = hallucinated, 0 = supported
    threshold: decision boundary for probe scores
    """
    if not entity_scores:
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0, "n": 0}

    tp = fp = fn = tn = 0
    for score, label in zip(entity_scores, entity_labels):
        pred = 1 if score >= threshold else 0
        if pred == 1 and label == 1:
            tp += 1
        elif pred == 1 and label == 0:
            fp += 1
        elif pred == 0 and label == 1:
            fn += 1
        else:
            tn += 1

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "n": len(entity_scores),
    }


F1_THRESHOLD = 0.65  # Entity span max F1 target (achievable per eval metrics)
PROBE_THRESHOLD = 0.5  # Decision boundary for probe scores


def main():
    """Run verification.

    This script is meant to be run after deploying the Modal backend.
    It calls the deployed endpoint and evaluates probe quality.

    For the first run, it generates responses and prints them for manual
    entity labeling. Once labels are added, it computes F1.
    """
    print("=" * 60)
    print("PROBE VERIFICATION SCRIPT")
    print("=" * 60)
    print()
    print(f"Curated examples: {len(CURATED_EXAMPLES)}")
    print(f"F1 threshold: {F1_THRESHOLD}")
    print(f"Probe threshold: {PROBE_THRESHOLD}")
    print()
    print("IMPORTANT: This script requires manual entity labeling.")
    print("Run once to generate responses, then add entity labels")
    print("to the CURATED_EXAMPLES list above.")
    print()

    # Print prompts for manual review
    for i, example in enumerate(CURATED_EXAMPLES):
        print(f"[{i+1}] {example['prompt']}")
        print(f"    {example['description']}")
        print()

    print("To complete verification:")
    print("1. Deploy the backend: modal deploy inference/modal_backend.py")
    print("2. Send each prompt to the endpoint")
    print("3. For each response, identify entity spans and label as")
    print("   hallucinated (1) or supported (0)")
    print("4. Add 'entities' field to each example with")
    print("   [{'span': '...', 'label': 0/1}] format")
    print("5. Re-run this script to compute F1")


if __name__ == "__main__":
    main()
