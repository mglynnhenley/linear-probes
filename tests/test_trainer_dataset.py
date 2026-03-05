from trainer.config import TrainingConfig, ProbeConfig, DatasetConfig


def test_probe_config_defaults():
    cfg = ProbeConfig(probe_id="test", model_name="meta-llama/Llama-3.1-8B-Instruct")
    assert cfg.layer == 16
    assert cfg.probe_id == "test"


def test_dataset_config():
    cfg = DatasetConfig(
        dataset_id="test_ds",
        hf_repo="obalcells/longfact-annotations",
        subset="Meta-Llama-3.1-8B-Instruct",
        split="train",
    )
    assert cfg.max_length == 1536
    assert cfg.pos_weight == 1.0


def test_training_config_from_yaml(tmp_path):
    yaml_content = """
probe_config:
  probe_id: "test_probe"
  model_name: "meta-llama/Llama-3.1-8B-Instruct"
  layer: 20

per_device_train_batch_size: 2
probe_head_lr: 0.001
max_steps: 100

train_datasets:
  - dataset_id: "ds1"
    hf_repo: "obalcells/longfact-annotations"
    subset: "Meta-Llama-3.1-8B-Instruct"
    split: "train"

eval_datasets:
  - dataset_id: "ds_eval"
    hf_repo: "obalcells/longfact-annotations"
    subset: "Meta-Llama-3.1-8B-Instruct"
    split: "test"

output_dir: "data/probes/test"
"""
    yaml_file = tmp_path / "config.yaml"
    yaml_file.write_text(yaml_content)

    cfg = TrainingConfig.from_yaml(yaml_file)
    assert cfg.probe_config.probe_id == "test_probe"
    assert cfg.probe_config.layer == 20
    assert cfg.per_device_train_batch_size == 2
    assert len(cfg.train_datasets) == 1
    assert cfg.train_datasets[0].hf_repo == "obalcells/longfact-annotations"
