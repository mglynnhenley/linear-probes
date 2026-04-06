"""Tests for model selector in Streamlit app."""


def test_model_configs_have_required_keys():
    """Each model config must have url, label, and timeout."""
    from app.streamlit_app import MODEL_CONFIGS

    for name, config in MODEL_CONFIGS.items():
        assert "url" in config, f"{name} missing 'url'"
        assert "label" in config, f"{name} missing 'label'"
        assert "timeout" in config, f"{name} missing 'timeout'"


def test_model_configs_not_empty():
    """At least one model must be configured."""
    from app.streamlit_app import MODEL_CONFIGS

    assert len(MODEL_CONFIGS) >= 1
