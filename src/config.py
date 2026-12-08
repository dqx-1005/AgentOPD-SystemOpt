from __future__ import annotations

from pathlib import Path
import yaml

ROOT = Path(__file__).resolve().parents[1]
SECTIONS = {"model", "data", "peft", "trl"}
MODEL_KEYS = {"student", "teacher", "student_revision", "teacher_revision"}
DATA_KEYS = {"path", "max_prompt_tokens", "split", "sha256"}
PEFT_KEYS = {"r", "lora_alpha", "lora_dropout", "target_modules"}


def merge(a: dict, b: dict) -> dict:
    out = dict(a)
    for key, value in b.items():
        if key not in out:
            raise ValueError(f"unknown config key: {key}")
        out[key] = merge(out[key], value) if isinstance(out[key], dict) and isinstance(value, dict) else value
    return out


def load_config(variant: str, smoke: bool = False) -> dict:
    if variant not in {"v0", "v1", "v2", "v3"}:
        raise ValueError(f"unknown variant: {variant}")
    cfg = yaml.safe_load((ROOT / "configs/base.yaml").read_text(encoding="utf-8"))
    cfg = merge(cfg, yaml.safe_load((ROOT / f"configs/{variant}.yaml").read_text(encoding="utf-8")))
    if smoke:
        cfg = merge(cfg, yaml.safe_load((ROOT / "configs/smoke.yaml").read_text(encoding="utf-8")))
    validate(cfg, variant)
    return cfg


def validate(cfg: dict, variant: str) -> None:
    if set(cfg) != SECTIONS or set(cfg["model"]) != MODEL_KEYS or set(cfg["data"]) != DATA_KEYS or set(cfg["peft"]) != PEFT_KEYS:
        raise ValueError("unknown or missing local config key")
    t = cfg["trl"]
    if t["use_vllm"] != (variant in {"v1", "v3"}):
        raise ValueError("variant and use_vllm disagree")
    attention = "sdpa" if variant in {"v2", "v3"} else "eager"
    if any(t[k]["attn_implementation"] != attention for k in ("model_init_kwargs", "teacher_model_init_kwargs")):
        raise ValueError("variant and attention backend disagree")
    if t["beta"] != 1.0 or t["vllm_mode"] != "colocate" or t["vllm_tensor_parallel_size"] != 1:
        raise ValueError("OPD objective or single GPU setting changed")
    if t["chat_template_kwargs"] != {"enable_thinking": False}:
        raise ValueError("thinking must be disabled")
    if "lm_head" in cfg["peft"]["target_modules"]:
        raise ValueError("lm_head LoRA is forbidden")
    if t["vllm_max_model_length"] < cfg["data"]["max_prompt_tokens"] + t["max_completion_length"]:
        raise ValueError("vLLM max length is too small")


def validate_trl_keys(cfg: dict, config_type: type) -> None:
    from dataclasses import fields
    allowed = {f.name for f in fields(config_type)}
    unknown = set(cfg["trl"]) - allowed
    if unknown:
        raise ValueError(f"TRL {config_type.__name__} does not support: {sorted(unknown)}")
