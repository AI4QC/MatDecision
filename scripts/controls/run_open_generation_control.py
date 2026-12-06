#!/usr/bin/env python3
"""Evaluate open-ended autoregressive generation controls on JARVIS MBJ & Spillage."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
import time

import numpy as np
import torch
from torch.nn import functional as F
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    f1_score,
    log_loss,
    roc_auc_score,
)
from scipy.optimize import minimize_scalar
from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration

from matdecision.core.config import ensure_builtins, load_plugins, representation
from matdecision.runtime import load_checkpoint, load_dataset


MODEL_REV = "15852e8c16360a2fea060d615a32b45270f8a8fc"
# MATDECISION_PHASE3_ROOT: root of the Phase 3 raw-data copy; the Qwen weights default to <root>/models/qwen3.5-2b-full.
PHASE3_ROOT = Path(os.environ.get("MATDECISION_PHASE3_ROOT", "raw-data/phase3"))
MODEL_DIR = os.environ.get("MATDECISION_QWEN_MODEL_DIR", str(PHASE3_ROOT / "models/qwen3.5-2b-full"))

ANSWER_RE = re.compile(r"(?:Answer|Final Answer|Option)\s*[:：]\s*\(?([AB])\)?", re.IGNORECASE)
FALLBACK_RE = re.compile(r"\b([AB])\b")
CONF_RE = re.compile(r"Confidence\s*[:：]\s*(\d{1,3}(?:\.\d+)?)\s*%?", re.IGNORECASE)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1048576), b""):
            h.update(chunk)
    return h.hexdigest()


def build_prompt(tokenizer, state: str, task: dict, mode: str) -> str:
    options = "".join(f"\n({chr(65 + i)}) {c}" for i, c in enumerate(task["classes"]))
    if mode == "free_cot":
        content = (
            f"Context:\n{state}\n\nQuestion: {task['question']}\nOptions:{options}\n"
            "Briefly explain your reasoning in 1-2 sentences, then end with 'Answer: A' or 'Answer: B' "
            "and 'Confidence: <0-100>%'."
        )
        enable_thinking = False
    elif mode == "free_thinking":
        content = (
            f"Context:\n{state}\n\nQuestion: {task['question']}\nOptions:{options}\n"
            "Reason step by step, then end with 'Answer: A' or 'Answer: B' and 'Confidence: <0-100>%'."
        )
        enable_thinking = True
    elif mode == "lora_unconstrained":
        content = (
            f"Context:\n{state}\n\nQuestion: {task['question']}\nOptions:{options}\n"
            "Answer with only the letter of the correct option."
        )
        enable_thinking = False
    else:
        raise ValueError(f"Unknown mode: {mode}")
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": content}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=enable_thinking,
    )


def parse_response(text: str, mode: str):
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
    if mode == "lora_unconstrained":
        s = cleaned.strip()
        strict_ok = s in ("A", "B")
        m = re.match(r"^\(?([AB])\)?\b", s) or FALLBACK_RE.search(s)
        pred = 1 if (m and m.group(1).upper() == "B") else (0 if m else None)
        return pred, strict_ok, None
    m = ANSWER_RE.search(cleaned)
    strict_ok = m is not None
    if not m:
        m = FALLBACK_RE.search(cleaned)
    pred = 1 if (m and m.group(1).upper() == "B") else (0 if m else None)
    cm = CONF_RE.search(cleaned)
    verb_conf = None
    if cm:
        val = float(cm.group(1))
        verb_conf = max(0.0, min(1.0, val / 100.0 if val > 1.0 else val))
    return pred, strict_ok, verb_conf


def extract_seq_logprob(scores, gen_tokens, tok_a: int, tok_b: int) -> tuple[float, float, float]:
    """Return (mean_seq_logp, first_tok_logit_a, first_tok_logit_b)."""
    l0 = scores[0].float()
    la, lb = float(l0[tok_a].item()), float(l0[tok_b].item())
    lps = []
    for step_logits, tid in zip(scores, gen_tokens):
        lps.append(float(F.log_softmax(step_logits.float(), dim=-1)[tid].item()))
    return (float(np.mean(lps)) if lps else -10.0), la, lb


def compute_metrics(probs: np.ndarray, targets: np.ndarray) -> dict:
    preds = probs.argmax(axis=1)
    p1 = probs[:, 1]
    nll = float(log_loss(targets, probs, labels=[0, 1]))
    onehot = np.eye(2)[targets]
    brier = float(np.mean(np.sum((probs - onehot) ** 2, axis=1)))
    conf = probs.max(axis=1)
    correct = (preds == targets).astype(float)
    bins = np.linspace(0.0, 1.0, 16)
    ece = 0.0
    for b0, b1 in zip(bins[:-1], bins[1:]):
        mask = (conf >= b0) & (conf <= b1 if b1 == 1.0 else conf < b1)
        if mask.any():
            ece += (mask.sum() / len(targets)) * abs(correct[mask].mean() - conf[mask].mean())

    order = np.argsort(-conf, kind="mergesort")
    sorted_err = 1.0 - correct[order]
    cum_risk = np.cumsum(sorted_err) / np.arange(1, len(targets) + 1)
    aurc = float(np.mean(cum_risk))
    idx80 = max(0, math.ceil(0.8 * len(targets)) - 1)
    risk80 = float(cum_risk[idx80])
    return dict(
        accuracy=float(accuracy_score(targets, preds)),
        balanced_accuracy=float(balanced_accuracy_score(targets, preds)),
        macro_f1=float(f1_score(targets, preds, average="macro")),
        roc_auc=float(roc_auc_score(targets, p1)),
        pr_auc=float(average_precision_score(targets, p1)),
        nll=nll,
        brier=brier,
        ece=float(ece),
        aurc=aurc,
        risk80=risk80,
    )


def fit_temperature(logits_2d: np.ndarray, targets: np.ndarray) -> float:
    def obj(log_t: float) -> float:
        t = math.exp(log_t)
        s = logits_2d / t
        p = np.exp(s - s.max(axis=1, keepdims=True))
        p /= p.sum(axis=1, keepdims=True)
        return float(log_loss(targets, p, labels=[0, 1]))

    base = obj(0.0)
    res = minimize_scalar(obj, bounds=(-5.0, 5.0), method="bounded")
    return math.exp(res.x) if res.fun < base else 1.0


def evaluate_partition(rows, rep_fn, task, model, tokenizer, tok_a: int, tok_b: int, mode: str, max_new_tokens: int, batch_size: int):
    records = []
    prompts = [build_prompt(tokenizer, rep_fn(r), task, mode) for r in rows]
    for start in range(0, len(rows), batch_size):
        batch_prompts = prompts[start : start + batch_size]
        batch_rows = rows[start : start + batch_size]
        enc = tokenizer(batch_prompts, return_tensors="pt", padding=True).to("cuda")
        prompt_len = enc["input_ids"].shape[1]
        with torch.no_grad():
            out = model.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                use_cache=True,
                return_dict_in_generate=True,
                output_scores=True,
            )
        for i, row in enumerate(batch_rows):
            gen_ids = out.sequences[i, prompt_len:]
            # Trim after eos if padded
            eos = tokenizer.eos_token_id
            if eos is not None and (gen_ids == eos).any():
                first_eos = int((gen_ids == eos).nonzero(as_tuple=True)[0][0].item())
                gen_ids = gen_ids[: first_eos + 1]
            step_scores = [s[i] for s in out.scores[: max(1, len(gen_ids))]]
            text = tokenizer.decode(gen_ids, skip_special_tokens=True)
            pred, strict_ok, verb_conf = parse_response(text, mode)
            seq_lp, la, lb = extract_seq_logprob(step_scores, gen_ids, tok_a, tok_b)

            if pred is None:
                # Fallback to argmax of first-step A vs B if unparseable
                pred_used = 1 if lb > la else 0
            else:
                pred_used = pred

            if mode == "lora_unconstrained":
                logit_pair = [la, lb]
            else:
                p_conf = verb_conf if verb_conf is not None else math.exp(max(-10.0, seq_lp))
                p_pos = p_conf if pred_used == 1 else (1.0 - p_conf)
                p_pos = max(1e-4, min(1.0 - 1e-4, p_pos))
                logit_pair = [math.log(1.0 - p_pos), math.log(p_pos)]

            records.append(
                dict(
                    id=row["id"],
                    target=int(row["label"]),
                    pred_parsed=pred,
                    pred_used=pred_used,
                    strict_parse=bool(strict_ok),
                    unparseable=bool(pred is None),
                    verb_conf=verb_conf,
                    seq_mean_logp=seq_lp,
                    generated_tokens=int(len(gen_ids)),
                    logits=logit_pair,
                    generated_text=text,
                )
            )
    return records


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--task", required=True, choices=("jarvis_mbj", "jarvis_spillage"))
    p.add_argument("--mode", required=True, choices=("free_cot", "free_thinking", "lora_unconstrained"))
    p.add_argument("--seed", type=int, default=17)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--benchmark-samples", type=int, default=1000)
    p.add_argument("--warmup", type=int, default=20)
    p.add_argument("--output", required=True)
    args = p.parse_args()

    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    if (out_dir / "full_run.json").exists():
        print("Already complete:", out_dir / "full_run.json")
        return

    ensure_builtins()
    data_dir = str(PHASE3_ROOT / "data/real-composition-grouped-v1" / args.task)
    cfg = {
        "mode": "pure",
        "data_dir": data_dir,
        "dataset": {"provider": "jsonl"},
        "representation": "geometry_c1_v1",
        "plugins": ["matdecision.extensions.geometry_probe", "matdecision.extensions.qwen_controls"],
    }
    load_plugins(cfg["plugins"])
    partitions, task_spec, metadata = load_dataset(cfg)
    rep_fn = representation(cfg)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR, revision=MODEL_REV, local_files_only=True, trust_remote_code=False)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    tok_a = tokenizer.encode("A", add_special_tokens=False)[0]
    tok_b = tokenizer.encode("B", add_special_tokens=False)[0]

    full_model = Qwen3_5ForConditionalGeneration.from_pretrained(
        MODEL_DIR, revision=MODEL_REV, local_files_only=True, trust_remote_code=False, dtype=torch.bfloat16
    ).cuda().eval()

    parent_cp = None
    if args.mode == "lora_unconstrained":
        if args.seed == 17:
            parent_cp = PHASE3_ROOT / "outputs" / f"qwen_generation-{args.task}-c1-r3" / "best.pt"
        else:
            parent_cp = PHASE3_ROOT / "multiseed-20261106/outputs" / f"qwen_generation-{args.task}-c1-r3-seed{args.seed}" / "best.pt"
        dec_model, _ = load_checkpoint(str(parent_cp), "cuda", plugins=cfg["plugins"])
        merged_backbone = dec_model.decision.backbone.merge_and_unload()
        if hasattr(merged_backbone, "gradient_checkpointing_disable"):
            merged_backbone.gradient_checkpointing_disable()
        full_model.model.language_model = merged_backbone
        full_model.eval()

    max_new = {"free_cot": 96, "free_thinking": 256, "lora_unconstrained": 16}[args.mode]

    cal_recs = evaluate_partition(partitions["cal"], rep_fn, task_spec, full_model, tokenizer, tok_a, tok_b, args.mode, max_new, args.batch_size)
    test_recs = evaluate_partition(partitions["test"], rep_fn, task_spec, full_model, tokenizer, tok_a, tok_b, args.mode, max_new, args.batch_size)

    def to_probs(logits_arr, temp=1.0):
        s = logits_arr / temp
        p_arr = np.exp(s - s.max(axis=1, keepdims=True))
        p_arr /= p_arr.sum(axis=1, keepdims=True)
        return p_arr

    cal_logits = np.array([r["logits"] for r in cal_recs])
    cal_targets = np.array([r["target"] for r in cal_recs])
    test_logits = np.array([r["logits"] for r in test_recs])
    test_targets = np.array([r["target"] for r in test_recs])

    T = fit_temperature(cal_logits, cal_targets)
    raw_metrics = compute_metrics(to_probs(test_logits, 1.0), test_targets)
    cal_metrics = compute_metrics(to_probs(test_logits, T), test_targets)

    gen_tokens_test = [r["generated_tokens"] for r in test_recs]
    parse_stats = dict(
        strict_parse_rate=float(np.mean([r["strict_parse"] for r in test_recs])),
        unparseable_rate=float(np.mean([r["unparseable"] for r in test_recs])),
        mean_generated_tokens=float(np.mean(gen_tokens_test)),
        p50_generated_tokens=float(np.percentile(gen_tokens_test, 50)),
        p95_generated_tokens=float(np.percentile(gen_tokens_test, 95)),
    )

    # Batch-one end-to-end latency benchmark on first 1000 sorted test materials
    bench_rows = sorted(partitions["test"], key=lambda r: r["id"])[: args.benchmark_samples]
    times = []
    for idx in range(args.warmup + len(bench_rows)):
        row = bench_rows[idx % len(bench_rows)]
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        prompt = build_prompt(tokenizer, rep_fn(row), task_spec, args.mode)
        enc = tokenizer(prompt, return_tensors="pt").to("cuda")
        with torch.no_grad():
            out = full_model.generate(**enc, max_new_tokens=max_new, do_sample=False, use_cache=True, return_dict_in_generate=True, output_scores=True)
        gen_ids = out.sequences[0, enc["input_ids"].shape[1] :]
        _ = parse_response(tokenizer.decode(gen_ids, skip_special_tokens=True), args.mode)
        torch.cuda.synchronize()
        if idx >= args.warmup:
            times.append(time.perf_counter() - t0)

    benchmark = dict(
        samples=len(times),
        warmup=args.warmup,
        p50_ms=float(np.percentile(times, 50) * 1000),
        p95_ms=float(np.percentile(times, 95) * 1000),
        materials_per_second=float(1.0 / np.mean(times)),
        gpu_name=torch.cuda.get_device_name(0),
    )

    with (out_dir / "test_predictions.jsonl").open("w") as f:
        for r in test_recs:
            f.write(json.dumps(r) + "\n")
    with (out_dir / "cal_predictions.jsonl").open("w") as f:
        for r in cal_recs:
            f.write(json.dumps(r) + "\n")

    metrics_payload = dict(raw=raw_metrics, calibrated=cal_metrics, temperature=T, parse_stats=parse_stats)
    (out_dir / "metrics.json").write_text(json.dumps(metrics_payload, indent=2) + "\n")
    (out_dir / "benchmark.json").write_text(json.dumps(benchmark, indent=2) + "\n")
    full_run = dict(
        status="complete",
        completed=True,
        finished_at_utc=datetime.now(timezone.utc).isoformat(),
        task=args.task,
        mode=args.mode,
        seed=args.seed,
        parent_checkpoint=str(parent_cp) if parent_cp else None,
        metadata=metadata,
        metrics=metrics_payload,
        benchmark=benchmark,
    )
    (out_dir / "full_run.json").write_text(json.dumps(full_run, indent=2) + "\n")
    print(json.dumps(dict(task=args.task, mode=args.mode, seed=args.seed, benchmark=benchmark, parse_stats=parse_stats, cal_metrics=cal_metrics)))


if __name__ == "__main__":
    main()
