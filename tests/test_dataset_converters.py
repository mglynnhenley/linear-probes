from trainer.types import AnnotatedSpan, ProbingItem
from trainer.dataset_converters import (
    MAP_LABEL_TO_SCALAR,
    prepare_longform_dataset,
    get_prepare_function,
)


def test_label_mapping():
    assert MAP_LABEL_TO_SCALAR["Supported"] == 0.0
    assert MAP_LABEL_TO_SCALAR["S"] == 0.0
    assert MAP_LABEL_TO_SCALAR["Not Supported"] == 1.0
    assert MAP_LABEL_TO_SCALAR["NS"] == 1.0
    assert MAP_LABEL_TO_SCALAR["Insufficient Information"] == 1.0
    assert MAP_LABEL_TO_SCALAR[None] == -100.0


def test_prepare_longform_dataset():
    fake_dataset = [
        {
            "conversation": [
                {"role": "user", "content": "Tell me about Einstein"},
                {"role": "assistant", "content": "Einstein was born in 1879 in Ulm."},
            ],
            "annotations": [
                {"span": "1879", "index": 22, "label": "Supported"},
                {"span": "Ulm", "index": 30, "label": "Supported"},
            ],
        }
    ]
    items = prepare_longform_dataset(fake_dataset)
    assert len(items) == 1
    assert items[0].prompt == "Tell me about Einstein"
    assert items[0].completion == "Einstein was born in 1879 in Ulm."
    assert len(items[0].spans) == 2
    assert items[0].spans[0].label == 0.0
    assert items[0].spans[1].label == 0.0


def test_prepare_longform_dataset_skips_invalid_span():
    fake_dataset = [
        {
            "conversation": [
                {"role": "user", "content": "test"},
                {"role": "assistant", "content": "response text"},
            ],
            "annotations": [
                {"span": "not in text at all xyz", "index": 0, "label": "Supported"},
                {"span": "response", "index": 0, "label": "Not Supported"},
            ],
        }
    ]
    items = prepare_longform_dataset(fake_dataset)
    assert len(items) == 1
    assert len(items[0].spans) == 1
    assert items[0].spans[0].span == "response"
    assert items[0].spans[0].label == 1.0


def test_get_prepare_function():
    fn = get_prepare_function("obalcells/longfact-annotations", "Meta-Llama-3.1-8B-Instruct")
    assert fn == prepare_longform_dataset

    from trainer.dataset_converters import prepare_triviaqa

    fn2 = get_prepare_function("obalcells/triviaqa-balanced", "Meta-Llama-3.1-8B-Instruct")
    assert fn2 == prepare_triviaqa
