"""Training engine: one function that runs a single configured experiment.

A run trains on the training hospitals, evaluates on both validation splits at
the end of every epoch, keeps the checkpoint with the best accuracy on the
unseen validation hospital, and stops early if that accuracy stops improving.
The test hospital is never touched here.

Regularisation used: weight decay (L2), dropout before the classifier head,
stochastic depth for ViTs, and early stopping on validation accuracy.

Usage:
    python -m hospitalshift.train --config configs/resnet50.yaml --run-id demo --set seed=1

AI attribution: this file was generated with Claude Code (Anthropic).
See ATTRIBUTION.md.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml

from .augment import AugmentConfig, GpuAugment
from .data import Camelyon17, SplitArrays, make_loader
from .metrics import classification_metrics
from .models import build_model, count_parameters, freeze_backbone
from .utils import (
    CONFIG_DIR,
    checkpoint_dir,
    deep_update,
    git_commit,
    limit_gpu_memory,
    load_yaml,
    read_json,
    run_dir,
    seed_everything,
    set_nested,
    write_json,
)

SELECTION_SPLIT = "val"  # the unseen validation hospital (official WILDS protocol)
SELECTION_METRIC = "accuracy"
EVAL_SPLITS = ("id_val", "val")


class DataCache:
    """Keeps split arrays in memory so consecutive runs in one process reuse them."""

    def __init__(self, dataset: Camelyon17 | None = None):
        self.dataset = dataset or Camelyon17()
        self._splits: dict[str, SplitArrays] = {}

    def get(self, split: str) -> SplitArrays:
        if split not in self._splits:
            self._splits[split] = self.dataset.load(split)
        return self._splits[split]

    def train_subset(self, n: int, seed: int) -> SplitArrays:
        key = f"train_subset_{n}_{seed}"
        if key not in self._splits:
            full = self.get("train")
            chosen = self.dataset.subset_rows("train", n, seed)
            position = np.searchsorted(full.rows, chosen)
            self._splits[key] = SplitArrays("train", full.images[position], full.labels[position], chosen)
        return self._splits[key]


def to_float(images_u8: torch.Tensor, device: torch.device) -> torch.Tensor:
    """uint8 [B, H, W, 3] on CPU -> float [B, 3, H, W] in [0, 1] on `device`."""
    return images_u8.to(device, non_blocking=True).permute(0, 3, 1, 2).float().div_(255.0)


def learning_rate(step: int, total_steps: int, cfg: dict) -> float:
    """Linear warm-up followed by cosine decay to zero."""
    base = cfg["lr"]
    if cfg["schedule"] == "none":
        return base
    warmup = max(1, int(cfg["warmup_fraction"] * total_steps))
    if step < warmup:
        return base * (step + 1) / warmup
    progress = (step - warmup) / max(1, total_steps - warmup)
    return base * 0.5 * (1 + math.cos(math.pi * min(progress, 1.0)))


def build_optimizer(model: torch.nn.Module, cfg: dict) -> torch.optim.Optimizer:
    parameters = [p for p in model.parameters() if p.requires_grad]
    if cfg["name"] == "adamw":
        return torch.optim.AdamW(parameters, lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    if cfg["name"] == "sgd":
        return torch.optim.SGD(
            parameters, lr=cfg["lr"], momentum=cfg["momentum"], weight_decay=cfg["weight_decay"]
        )
    raise ValueError(f"Unknown optimizer {cfg['name']!r}")


@torch.no_grad()
def predict(
    model: torch.nn.Module,
    split: SplitArrays,
    batch_size: int,
    device: torch.device,
    amp: bool = True,
    return_embeddings: bool = False,
) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    """Logits (and optionally pooled embeddings) for every patch of a split, in order."""
    model.eval()
    assert not model.training, "evaluation must not use batch statistics"
    logits, embeddings = [], []
    for images, _, _ in make_loader(split, batch_size, shuffle=False):
        x = to_float(images, device)
        with torch.autocast(device.type, dtype=torch.float16, enabled=amp and device.type == "cuda"):
            if return_embeddings:
                features = model.embed(x)
                out = model.backbone.get_classifier()(features)
                embeddings.append(features.float().cpu().numpy())
            else:
                out = model(x)
        logits.append(out.float().cpu().numpy())
    logits = np.concatenate(logits)
    return (logits, np.concatenate(embeddings)) if return_embeddings else logits


def save_predictions(directory: Path, split: SplitArrays, logits: np.ndarray) -> None:
    np.savez_compressed(
        directory / f"preds_{split.name}.npz",
        logits=logits.astype(np.float16),
        labels=split.labels.astype(np.int8),
        rows=split.rows.astype(np.int32),
    )


def train_run(config: dict, run_id: str, cache: DataCache | None = None, verbose: bool = True) -> dict:
    """Train one model as described by `config`; return (and store) its summary.

    A run that already has a summary is skipped. A run interrupted between
    epochs resumes from its last completed epoch.
    """
    out_dir = run_dir(run_id)
    ckpt_dir = checkpoint_dir(run_id)
    summary_path = out_dir / "summary.json"
    if summary_path.exists():
        return read_json(summary_path)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cache = cache or DataCache()
    seed = int(config["seed"])
    seed_everything(seed)
    torch.backends.cudnn.benchmark = True
    if device.type == "cuda":
        limit_gpu_memory()
        torch.cuda.reset_peak_memory_stats()

    m_cfg, d_cfg, o_cfg, t_cfg = config["model"], config["data"], config["optim"], config["train"]

    # ---- data -----------------------------------------------------------------
    if d_cfg.get("train_subset"):
        train = cache.train_subset(int(d_cfg["train_subset"]), int(d_cfg.get("subset_seed", 0)))
    else:
        train = cache.get("train")
    if d_cfg.get("shuffle_labels"):
        # Sanity check only: with labels decoupled from images, validation accuracy must be ~50%.
        rng = np.random.default_rng(seed)
        train = SplitArrays("train", train.images, rng.permutation(train.labels), train.rows)
    evals = {name: cache.get(name) for name in EVAL_SPLITS}

    # ---- model ----------------------------------------------------------------
    model = build_model(
        m_cfg["name"],
        pretrained=m_cfg["pretrained"],
        image_size=m_cfg["image_size"],
        drop_rate=m_cfg["drop_rate"],
        drop_path_rate=m_cfg["drop_path_rate"],
    ).to(device)
    if m_cfg.get("freeze_backbone"):
        freeze_backbone(model)

    augment = GpuAugment(AugmentConfig(**config["augment"]), seed=seed, device=device)
    optimizer = build_optimizer(model, o_cfg)
    amp = bool(t_cfg["amp"]) and device.type == "cuda"
    scaler = torch.amp.GradScaler(device.type, enabled=amp)

    batch_size, accumulate = int(t_cfg["batch_size"]), int(o_cfg.get("accumulate", 1))
    steps_per_epoch = len(train) // batch_size
    if t_cfg.get("max_steps"):
        steps_per_epoch = min(steps_per_epoch, int(t_cfg["max_steps"]))
    epochs = int(t_cfg["epochs"])
    total_updates = math.ceil(steps_per_epoch * epochs / accumulate)

    state = {"epoch": 0, "update": 0, "best": -1.0, "best_epoch": 0, "bad_epochs": 0, "history": []}
    last_path, best_path = ckpt_dir / "last.pt", ckpt_dir / "best.pt"
    if last_path.exists():
        saved = torch.load(last_path, map_location=device, weights_only=False)
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        scaler.load_state_dict(saved["scaler"])
        state = saved["state"]
        if verbose:
            print(f"[{run_id}] resuming after epoch {state['epoch']}")
    else:
        (out_dir / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")

    log_path = out_dir / "metrics.jsonl"
    started = time.time()
    train_seconds, eval_seconds, images_seen = 0.0, 0.0, 0

    def log(record: dict) -> None:
        with log_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record) + "\n")

    # ---- epochs ---------------------------------------------------------------
    stopped_early = False
    best_logits: dict[str, np.ndarray] | None = None
    for epoch in range(state["epoch"] + 1, epochs + 1):
        model.train()
        if m_cfg.get("freeze_backbone"):
            model.backbone.eval()  # keep normalisation statistics fixed when probing
            model.backbone.get_classifier().train()
        loader = make_loader(train, batch_size, shuffle=True, seed=seed * 1000 + epoch, drop_last=True)
        epoch_start = time.time()
        lr = learning_rate(state["update"], total_updates, o_cfg)
        optimizer.zero_grad(set_to_none=True)

        for step, (images, labels, _) in enumerate(loader, start=1):
            if step > steps_per_epoch:
                break
            x = augment(to_float(images, device))
            y = labels.to(device, non_blocking=True)
            with torch.autocast(device.type, dtype=torch.float16, enabled=amp):
                loss = F.cross_entropy(model(x), y)
            scaler.scale(loss / accumulate).backward()

            if step % accumulate == 0 or step == steps_per_epoch:
                lr = learning_rate(state["update"], total_updates, o_cfg)
                for group in optimizer.param_groups:
                    group["lr"] = lr
                if o_cfg.get("grad_clip"):
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), o_cfg["grad_clip"])
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                state["update"] += 1

            if step % t_cfg["log_every"] == 0:
                elapsed = time.time() - epoch_start
                log(
                    {
                        "type": "train",
                        "epoch": round(epoch - 1 + step / steps_per_epoch, 4),
                        "step": (epoch - 1) * steps_per_epoch + step,
                        "loss": round(loss.item(), 5),
                        "lr": lr,
                        "images_per_s": round(step * batch_size / elapsed, 1),
                    }
                )

        if device.type == "cuda":
            torch.cuda.synchronize()
        epoch_seconds = time.time() - epoch_start
        train_seconds += epoch_seconds
        images_seen += steps_per_epoch * batch_size

        # ---- validation, once per epoch ---------------------------------------
        epoch_metrics, epoch_logits = {}, {}
        eval_start = time.time()
        for name, split in evals.items():
            epoch_logits[name] = predict(model, split, int(t_cfg["eval_batch_size"]), device, amp)
            epoch_metrics[name] = classification_metrics(epoch_logits[name], split.labels)
            log({"type": "eval", "epoch": epoch, "split": name, **epoch_metrics[name]})
        eval_seconds += time.time() - eval_start

        score = epoch_metrics[SELECTION_SPLIT][SELECTION_METRIC]
        state["history"].append({"epoch": epoch, "seconds": round(epoch_seconds, 1), **{
            f"{name}_{key}": value for name, m in epoch_metrics.items() for key, value in m.items() if key != "n"
        }})
        if score > state["best"]:
            state.update(best=score, best_epoch=epoch, bad_epochs=0)
            torch.save(model.state_dict(), best_path)
            best_logits = epoch_logits  # predictions of the selected checkpoint
        else:
            state["bad_epochs"] += 1
        state["epoch"] = epoch
        torch.save(
            {"model": model.state_dict(), "optimizer": optimizer.state_dict(),
             "scaler": scaler.state_dict(), "state": state},
            last_path,
        )
        if verbose:
            print(
                f"[{run_id}] epoch {epoch}/{epochs}  "
                f"id_val acc {epoch_metrics['id_val']['accuracy']:.4f}  "
                f"val acc {epoch_metrics['val']['accuracy']:.4f}  "
                f"({steps_per_epoch * batch_size / epoch_seconds:,.0f} img/s, {epoch_seconds:.0f}s)",
                flush=True,
            )
        if state["bad_epochs"] >= int(t_cfg["early_stop_patience"]):
            stopped_early = True
            break

    # ---- predictions of the selected checkpoint ---------------------------------
    if best_logits is None:
        # A resumed run did not see the best epoch in this process, so recompute.
        model.load_state_dict(torch.load(best_path, map_location=device, weights_only=True))
        best_logits = {
            name: predict(model, split, int(t_cfg["eval_batch_size"]), device, amp) for name, split in evals.items()
        }
    final_metrics = {}
    for name, split in evals.items():
        save_predictions(out_dir, split, best_logits[name])
        final_metrics[name] = classification_metrics(best_logits[name], split.labels)

    summary = {
        "run_id": run_id,
        "config": config,
        "git_commit": git_commit(),
        "model_timm_name": model.spec.timm_name,
        "parameters": count_parameters(model),
        "trainable_parameters": count_parameters(model, trainable_only=True),
        "train_patches": len(train),
        "train_images_per_epoch": steps_per_epoch * batch_size,
        "epochs_run": state["epoch"],
        "best_epoch": state["best_epoch"],
        "stopped_early": stopped_early,
        "selection": f"{SELECTION_SPLIT}_{SELECTION_METRIC}",
        "metrics": final_metrics,
        "history": state["history"],
        "train_images_per_s": round(images_seen / train_seconds, 1) if train_seconds else None,
        "train_seconds": round(train_seconds, 1),
        "eval_seconds": round(eval_seconds, 1),
        "wall_seconds": round(time.time() - started, 1),
        "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2) if device.type == "cuda" else None,
        "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
    }
    write_json(summary_path, summary)
    last_path.unlink(missing_ok=True)

    del model, optimizer, scaler
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return summary


def resolve_config(config_path: Path | str | None, overrides: dict | None = None) -> dict:
    """base.yaml, then the experiment file's `defaults`, then explicit overrides."""
    config = load_yaml(CONFIG_DIR / "base.yaml")
    if config_path:
        config = deep_update(config, load_yaml(config_path).get("defaults", {}))
    for key, value in (overrides or {}).items():
        set_nested(config, key, value)
    return config


def main() -> None:
    parser = argparse.ArgumentParser(description="Train one Camelyon17-WILDS model.")
    parser.add_argument("--config", type=Path, default=None, help="experiment YAML with a `defaults` block")
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="e.g. optim.lr=3e-5 seed=1")
    args = parser.parse_args()

    overrides = {}
    for item in args.set:
        key, value = item.split("=", 1)
        parsed = yaml.safe_load(value)
        if isinstance(parsed, str):
            try:
                parsed = float(parsed)  # YAML reads "3e-5" as text
            except ValueError:
                pass
        overrides[key] = parsed
    summary = train_run(resolve_config(args.config, overrides), args.run_id)
    print(json.dumps(summary["metrics"], indent=2))


if __name__ == "__main__":
    main()
