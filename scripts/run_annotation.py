"""CLI entry point for the annotation pipeline."""

import argparse
import asyncio
import logging

from annotator.runner import AnnotationConfig, run_annotation_pipeline

logging.basicConfig(level=logging.INFO)


def main():
    parser = argparse.ArgumentParser(description="Annotate LLM completions with Claude")
    parser.add_argument("--model_id", default="claude-sonnet-4-20250514")
    parser.add_argument("--hf_dataset_name", required=True)
    parser.add_argument("--hf_dataset_subset", default="")
    parser.add_argument("--hf_dataset_split", default="test")
    parser.add_argument("--output_hf_dataset_name", required=True)
    parser.add_argument("--output_hf_dataset_subset", default="")
    parser.add_argument("--output_hf_dataset_split", default="test")
    parser.add_argument("--parallel", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--max_concurrent_tasks", type=int, default=10)
    parser.add_argument("--no_push", action="store_true")

    args = parser.parse_args()

    cfg = AnnotationConfig(
        model_id=args.model_id,
        hf_dataset_name=args.hf_dataset_name,
        hf_dataset_subset=args.hf_dataset_subset,
        hf_dataset_split=args.hf_dataset_split,
        output_hf_dataset_name=args.output_hf_dataset_name,
        output_hf_dataset_subset=args.output_hf_dataset_subset,
        output_hf_dataset_split=args.output_hf_dataset_split,
        parallel=args.parallel,
        max_concurrent_tasks=args.max_concurrent_tasks,
        push_to_hf=not args.no_push,
    )

    asyncio.run(run_annotation_pipeline(cfg))


if __name__ == "__main__":
    main()
