import json
import tempfile
from pathlib import Path

from utils.file_utils import save_jsonl, load_jsonl, save_json, load_yaml
from utils.string_utils import try_matching_span_in_text


def test_save_and_load_jsonl():
    with tempfile.NamedTemporaryFile(suffix=".jsonl", delete=False, mode="w") as f:
        path = Path(f.name)

    save_jsonl({"a": 1}, path, append=False)
    save_jsonl({"b": 2}, path, append=True)
    items = load_jsonl(path)
    assert len(items) == 2
    assert items[0] == {"a": 1}
    assert items[1] == {"b": 2}
    path.unlink()


def test_load_yaml(tmp_path):
    yaml_file = tmp_path / "test.yaml"
    yaml_file.write_text("key: value\nnum: 42\n")
    result = load_yaml(yaml_file)
    assert result == {"key": "value", "num": 42}


def test_try_matching_span_exact():
    text = "Albert Einstein was born in 1879 in Ulm."
    match, idx = try_matching_span_in_text("1879", text)
    assert match == "1879"
    assert idx == 28


def test_try_matching_span_fuzzy():
    text = "Albert Einstein was born in 1879 in Ulm."
    match, idx = try_matching_span_in_text("1879 in", text)
    assert match is not None
    assert "1879" in match


def test_try_matching_span_not_found():
    text = "Albert Einstein was born in 1879 in Ulm."
    match, idx = try_matching_span_in_text("quantum computing", text, min_similarity=0.8)
    assert match is None
