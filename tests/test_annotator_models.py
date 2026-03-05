from annotator.models import AnnotatedSpan, DatasetItem


def test_annotated_span():
    span = AnnotatedSpan(
        span="Munich",
        index=50,
        label="Not Supported",
        reasoning="Born in Ulm, not Munich",
    )
    assert span.span == "Munich"
    assert span.index == 50
    assert span.label == "Not Supported"


def test_annotated_span_nullable():
    span = AnnotatedSpan(span="test", index=None, label=None, reasoning="")
    assert span.index is None
    assert span.label is None


def test_dataset_item():
    item = DatasetItem(
        conversation=[
            {"role": "user", "content": "Tell me about Einstein"},
            {"role": "assistant", "content": "Einstein was born in Munich..."},
        ]
    )
    assert item.annotations is None
    assert len(item.conversation) == 2


def test_dataset_item_with_annotations():
    item = DatasetItem(
        conversation=[
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "Hi there"},
        ],
        annotations=[
            AnnotatedSpan(span="Hi", index=0, label="Supported", reasoning="greeting"),
        ],
    )
    assert len(item.annotations) == 1


def test_dataset_item_roundtrip():
    item = DatasetItem(
        conversation=[{"role": "user", "content": "test"}, {"role": "assistant", "content": "resp"}],
        annotations=[AnnotatedSpan(span="resp", index=0, label="Supported", reasoning="ok")],
    )
    d = item.model_dump()
    restored = DatasetItem.model_validate(d)
    assert restored.annotations[0].span == "resp"
