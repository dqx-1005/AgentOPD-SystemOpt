#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import load_config, validate_trl_keys
from src.dataset_adapter import sha256


def compatible_tokenizers(student, teacher):
    if student.get_vocab() != teacher.get_vocab():
        raise ValueError("teacher/student token-to-id vocabularies differ")
    for key in ("pad_token_id", "eos_token_id", "bos_token_id"):
        if getattr(student, key) != getattr(teacher, key):
            raise ValueError(f"teacher/student {key} differ")


def resolve_model_source(value: str) -> tuple[str, bool]:
    """Accept a Hub model ID or an existing local Transformers model directory."""
    path = Path(value).expanduser()
    if path.is_dir():
        if not (path / "config.json").is_file():
            raise ValueError(f"local model directory lacks config.json: {path}")
        return str(path.resolve()), True
    if value.startswith(("/", "\\", ".", "~")) or Path(value).is_absolute():
        raise FileNotFoundError(f"local model directory does not exist: {path}")
    return value, False


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--variant", choices=["v0", "v1", "v2", "v3"], required=True)
    p.add_argument("--data", type=Path, default=None)
    p.add_argument("--student-model", help="local model directory or Hub model ID; overrides OPD_STUDENT_MODEL")
    p.add_argument("--teacher-model", help="local model directory or Hub model ID; overrides OPD_TEACHER_MODEL")
    p.add_argument("--student-revision")
    p.add_argument("--teacher-revision")
    p.add_argument("--output", type=Path)
    p.add_argument("--steps", type=int)
    p.add_argument("--warmup", type=int, default=0)
    p.add_argument("--batch-size", type=int, help="override the per-device training batch size")
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--profile", action="store_true", help="capture a separate short PyTorch trace; exclude from formal timing")
    p.add_argument("--save-adapter", action="store_true", help="save the final LoRA adapter for evaluation")
    p.add_argument("--check-config", action="store_true")
    args = p.parse_args()
    cfg = load_config(args.variant, args.smoke)
    if args.steps is not None:
        cfg["trl"]["max_steps"] = args.steps + args.warmup
    if args.data is not None:
        cfg["data"]["path"] = str(args.data)
    if args.batch_size is not None:
        if args.batch_size < 1:
            p.error("--batch-size must be positive")
        cfg["trl"]["per_device_train_batch_size"] = args.batch_size
    student_source = args.student_model or os.environ.get("OPD_STUDENT_MODEL")
    teacher_source = args.teacher_model or os.environ.get("OPD_TEACHER_MODEL")
    if student_source:
        cfg["model"]["student"], student_local = resolve_model_source(student_source)
    else:
        student_local = Path(cfg["model"]["student"]).is_dir()
    if teacher_source:
        cfg["model"]["teacher"], teacher_local = resolve_model_source(teacher_source)
    else:
        teacher_local = Path(cfg["model"]["teacher"]).is_dir()
    student_revision = args.student_revision or os.environ.get("OPD_STUDENT_REVISION")
    teacher_revision = args.teacher_revision or os.environ.get("OPD_TEACHER_REVISION")
    if student_revision:
        cfg["model"]["student_revision"] = student_revision
    if teacher_revision:
        cfg["model"]["teacher_revision"] = teacher_revision
    if args.check_config:
        print(json.dumps(cfg, indent=2))
        return
    if args.output is None:
        p.error("--output is required for training")
    import torch
    from datasets import Dataset
    from peft import LoraConfig
    from transformers import AutoTokenizer
    from trl import DistillationConfig, DistillationTrainer
    from src.metrics_callback import GpuSampler, make_callback
    if not torch.cuda.is_available():
        raise RuntimeError("training requires CUDA")
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("GPU does not support BF16")
    validate_trl_keys(cfg, DistillationConfig)
    data_path = Path(cfg["data"]["path"])
    if not data_path.is_file():
        raise FileNotFoundError(data_path)
    rows = [json.loads(line) for line in data_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    rows = [r for r in rows if r["split"] == cfg["data"]["split"]]
    if not rows:
        raise ValueError("no train examples")
    if any(r["prompt_tokens"] > cfg["data"]["max_prompt_tokens"] for r in rows):
        raise ValueError("data contains overlength prompt")
    manifest = data_path.with_suffix(".manifest.json")
    if manifest.exists() and json.loads(manifest.read_text(encoding="utf-8"))["output_sha256"] != sha256(data_path):
        raise ValueError("data hash does not match manifest")
    student = AutoTokenizer.from_pretrained(cfg["model"]["student"], revision=None if student_local else cfg["model"]["student_revision"])
    teacher = AutoTokenizer.from_pretrained(cfg["model"]["teacher"], revision=None if teacher_local else cfg["model"]["teacher_revision"])
    compatible_tokenizers(student, teacher)
    args.output.mkdir(parents=True, exist_ok=False)
    import yaml
    (args.output / "config_resolved.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    (args.output / "run_meta.json").write_text(json.dumps({"variant": args.variant, "data_sha256": sha256(data_path),
        "student": cfg["model"]["student"], "teacher": cfg["model"]["teacher"],
        "student_revision": cfg["model"]["student_revision"], "teacher_revision": cfg["model"]["teacher_revision"],
        "seed": cfg["trl"]["seed"], "warmup": args.warmup}, indent=2), encoding="utf-8")
    trl_kwargs = dict(cfg["trl"])
    trl_kwargs["output_dir"] = str(args.output / "checkpoint")
    if not student_local:
        trl_kwargs["model_init_kwargs"]["revision"] = cfg["model"]["student_revision"]
    if not teacher_local:
        trl_kwargs["teacher_model_revision"] = cfg["model"]["teacher_revision"]
    trainer_args = DistillationConfig(**trl_kwargs)
    peft_config = LoraConfig(task_type="CAUSAL_LM", **cfg["peft"])
    trainer = DistillationTrainer(model=cfg["model"]["student"], teacher_model=cfg["model"]["teacher"],
        args=trainer_args, train_dataset=Dataset.from_list([{"prompt": r["prompt"]} for r in rows]),
        processing_class=student, peft_config=peft_config,
        callbacks=[make_callback(args.output / "steps.jsonl", args.warmup)])
    if getattr(trainer.model.config, "_attn_implementation", None) != trl_kwargs["model_init_kwargs"]["attn_implementation"]:
        raise RuntimeError("student attention implementation did not apply")
    for teacher_model in trainer.teacher_models.values():
        teacher_model.eval()
        for p in teacher_model.parameters():
            p.requires_grad_(False)
        if getattr(teacher_model.config, "_attn_implementation", None) != trl_kwargs["teacher_model_init_kwargs"]["attn_implementation"]:
            raise RuntimeError("teacher attention implementation did not apply")
        if any(p.requires_grad for p in teacher_model.parameters()):
            raise RuntimeError("teacher is not frozen")
    if any("lm_head" in n and p.requires_grad for n, p in trainer.model.named_parameters()):
        raise RuntimeError("lm_head unexpectedly trainable")
    initial_lora = {n: p.detach().cpu().clone() for n, p in trainer.model.named_parameters() if "lora_" in n and p.requires_grad}
    if not initial_lora:
        raise RuntimeError("no trainable LoRA parameters")
    sampler = GpuSampler(args.output / "gpu_metrics.csv")
    sampler.start()
    started = time.perf_counter()
    try:
        if args.profile:
            from torch.profiler import profile, ProfilerActivity
            with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA], record_shapes=True, profile_memory=True) as profiler:
                result = trainer.train()
            profiler.export_chrome_trace(str(args.output / "torch_trace.json"))
        else:
            result = trainer.train()
    finally:
        sampler.stop()
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - started
    adapter_changed = any(not torch.equal(initial_lora[n], p.detach().cpu()) for n, p in trainer.model.named_parameters() if n in initial_lora)
    if not adapter_changed:
        raise RuntimeError("LoRA adapter did not change")
    last_synced_step = getattr(trainer, "_last_loaded_step", None) if cfg["trl"]["use_vllm"] else None
    if cfg["trl"]["use_vllm"] and last_synced_step != trainer.state.global_step - 1:
        raise RuntimeError(f"vLLM weights were not synced at latest generation step: {last_synced_step}")
    summary = {"variant": args.variant, "steps": trainer.state.global_step, "warmup": args.warmup,
               "train_wall_s": elapsed, "train_loss": result.training_loss,
               "trainable_parameters": sum(p.numel() for p in trainer.model.parameters() if p.requires_grad),
               "adapter_changed": adapter_changed, "last_vllm_synced_step": last_synced_step}
    summary["teacher_loaded_in_4bit"] = all(
        getattr(model, "is_loaded_in_4bit", False) for model in trainer.teacher_models.values()
    )
    if args.save_adapter:
        adapter_path = args.output / "adapter"
        trainer.save_model(str(adapter_path))
        if not (adapter_path / "adapter_config.json").is_file():
            raise RuntimeError("LoRA adapter was not saved")
        summary["adapter"] = str(adapter_path.resolve())
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
