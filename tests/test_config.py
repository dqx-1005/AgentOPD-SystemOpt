import pytest
from src.config import load_config, validate_trl_keys


def test_matrix():
    assert [load_config(v)["trl"]["use_vllm"] for v in ("v0", "v1", "v2", "v3")] == [False, True, False, True]
    assert [load_config(v)["trl"]["model_init_kwargs"]["attn_implementation"] for v in ("v0", "v1", "v2", "v3")] == ["eager", "eager", "sdpa", "sdpa"]


def test_unknown_trl_field_fails():
    cfg = load_config("v0")
    cfg["trl"]["made_up_field"] = 1
    from dataclasses import dataclass
    @dataclass
    class FakeConfig:
        max_steps: int = 1
    with pytest.raises(ValueError):
        validate_trl_keys(cfg, FakeConfig)

