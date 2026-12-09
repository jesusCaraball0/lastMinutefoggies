"""Train the opponent move model.

    python -m opponent_model.train --data game_data_1700 --cache out/cache/opponent_<snapshot>_elo1700.npz \
        --out out/opponent/run1

Split: random by game (train/val/test), seed fixed. Loss: cross-entropy of the
played move over the legal moves. Optimizer: Muon on the trunk's 2-D weight
matrices, AdamW on everything else (embeddings, norms, pair biases). Warmup then
cosine decay. Keeps the checkpoint with the best validation log-loss, then fits
a temperature on validation and reports test metrics with it.

Metrics (nats per move): ``nll`` and the uniform-over-legal baseline
``uniform_nll``; ``top1``/``top5`` accuracy.
"""
import argparse
import json
import math
from pathlib import Path
import time

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from opponent_model.dataset import OpponentMoveDataset, split_by_game
from opponent_model.model import ModelConfig, OpponentModel


def param_groups(model):
    """Muon for 2-D matrices inside the transformer blocks and the q/k head;
    AdamW for embeddings, norms, flag projection, pair biases and smolgen's
    shared output map (a 4096-wide generator, not a hidden layer)."""
    muon, adam = [], []
    for name, p in model.named_parameters():
        matrix = p.ndim == 2 and (name.startswith("blocks.") or name in ("q.weight", "k.weight"))
        (muon if matrix else adam).append(p)
    return muon, adam


def batch_to(batch, device):
    return {k: v.to(device, non_blocking=True) for k, v in batch.items()}


@torch.no_grad()
def evaluate(model, loader, device, temperature=1.0, max_batches=None, autocast=None, desc=None):
    model.eval()
    total = dict(n=0, nll=0.0, uniform_nll=0.0, top1=0, top5=0)
    count = len(loader) if max_batches is None else min(max_batches, len(loader))
    bar = tqdm(total=count, desc=desc, leave=False, dynamic_ncols=True, disable=desc is None)
    for i, batch in enumerate(loader):
        if max_batches is not None and i >= max_batches:
            break
        b = batch_to(batch, device)
        with autocast or torch.autocast("cpu", enabled=False):
            logits = model(b["views"], b["moves"], b["legal"])
        logits = logits.float() / temperature
        logp = torch.log_softmax(logits, -1)
        target = b["target"]
        total["nll"] += -logp.gather(1, target[:, None]).sum().item()
        total["uniform_nll"] += torch.log(b["legal"].sum(-1).float()).sum().item()
        top = logits.topk(5, -1).indices
        total["top1"] += (top[:, 0] == target).sum().item()
        total["top5"] += (top == target[:, None]).any(-1).sum().item()
        total["n"] += len(target)
        bar.update()
    bar.close()
    n = max(total["n"], 1)
    model.train()
    return dict(n=total["n"], nll=total["nll"] / n, uniform_nll=total["uniform_nll"] / n,
                top1=total["top1"] / n, top5=total["top5"] / n)


@torch.no_grad()
def fit_temperature(model, loader, device, autocast=None):
    """Temperature minimising validation log-loss (golden-section on log T)."""
    model.eval()
    logits, targets = [], []
    for batch in tqdm(loader, desc="temperature", leave=False, dynamic_ncols=True):
        b = batch_to(batch, device)
        with autocast or torch.autocast("cpu", enabled=False):
            out = model(b["views"], b["moves"], b["legal"])
        logits.append(out.float().cpu())
        targets.append(b["target"].cpu())
    model.train()
    if not logits:
        return 1.0
    logits, targets = torch.cat(logits), torch.cat(targets)

    def nll(log_t):
        lp = torch.log_softmax(logits / math.exp(log_t), -1)
        return -lp.gather(1, targets[:, None]).mean().item()

    a, b = math.log(0.25), math.log(4.0)
    g = (math.sqrt(5) - 1) / 2
    c, d = b - g * (b - a), a + g * (b - a)
    for _ in range(40):
        if nll(c) < nll(d):
            b = d
        else:
            a = c
        c, d = b - g * (b - a), a + g * (b - a)
    return math.exp((a + b) / 2)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", type=Path, required=True, help="directory of replay JSON files")
    p.add_argument("--cache", type=Path, required=True,
                   help="dataset cache .npz (built on first use; see AGENTS.md)")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--min-elo", type=float, default=1700,
                   help="mover's current Elo cutoff; negative keeps every mover (games without ratings too)")
    p.add_argument("--window", type=int, default=8)
    p.add_argument("--layers", type=int, default=10)
    p.add_argument("--dim", type=int, default=256)
    p.add_argument("--heads", type=int, default=8)
    p.add_argument("--dropout", type=float, default=0.0)
    p.add_argument("--pair-bias", choices=("smolgen", "static", "none"), default="smolgen",
                   help="square-pair attention bias (default: Leela's smolgen)")
    p.add_argument("--qk-norm", action="store_true",
                   help="LayerNorm each head's q and k (bounds attention scores; fp16-safe)")
    p.add_argument("--sandwich-norm", action="store_true",
                   help="LayerNorm each block's attention/MLP output before the residual add")
    p.add_argument("--smolgen-cap", type=float, default=0.0,
                   help="soft cap on the smolgen bias, cap*tanh(b/cap); 0 = off (try 10)")
    p.add_argument("--split", type=float, nargs=3, default=(0.98, 0.01, 0.01),
                   help="train/val/test fractions by game; 1%% of the full download is ~137k decisions")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--epochs", type=float, default=2,
                   help="passes over the training split (2 for the full >= 1700 download)")
    p.add_argument("--batch", type=int, default=256,
                   help="fp32: one step of the 10-layer model needs ~1.9 GB at 128, ~4.2 GB at 256 and "
                        "~6.1 GB at 512 (measured); bf16 roughly halves activations. On a Mac that "
                        "memory is shared with system RAM")
    p.add_argument("--precision", choices=("auto", "bf16", "fp16", "fp32"), default="auto",
                   help="autocast dtype for the forward pass; auto = bf16 on mps and cuda, fp32 on cpu. "
                        "fp16 (with loss scaling) is faster on older Apple GPUs but overflowed to NaN "
                        "after ~1.5 h of the first full run. "
                        "Weights and optimizer state stay fp32")
    p.add_argument("--muon-lr", type=float, default=0.01)
    p.add_argument("--adam-lr", type=float, default=1.5e-4)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--warmup", type=int, default=500, help="warmup steps")
    p.add_argument("--eval-every", type=int, default=2000,
                   help="steps between full validations (checkpoint selection)")
    p.add_argument("--quick-eval-every", type=int, default=250,
                   help="steps between quick validations on the first --quick-eval-batches val batches")
    p.add_argument("--quick-eval-batches", type=int, default=40)
    p.add_argument("--log-every", type=int, default=25, help="steps between progress-bar updates")
    p.add_argument("--workers", type=int, default=2,
                   help="DataLoader worker processes (each holds a copy of the dataset on macOS)")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else
                   "mps" if torch.backends.mps.is_available() else "cpu")
    p.add_argument("--init", type=Path, default=None,
                   help="start from this checkpoint's weights (e.g. a previous run's best.pt); "
                        "optimizer state and schedule start fresh")
    p.add_argument("--nan-patience", type=int, default=200,
                   help="stop if the train loss or gradient is non-finite for this many steps in a row")
    p.add_argument("--max-steps", type=int, default=None, help="stop early (smoke tests)")
    p.add_argument("--max-minutes", type=float, default=None,
                   help="time budget: the cosine schedule follows elapsed time and training stops "
                        "at the budget (short test runs); validation runs at the end")
    args = p.parse_args(argv)

    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    args.out.mkdir(parents=True, exist_ok=True)
    paths = sorted(args.data.glob("*.json"))
    min_elo = None if args.min_elo < 0 else args.min_elo
    dataset = OpponentMoveDataset(paths, window=args.window, min_elo=min_elo, cache=args.cache,
                                  progress=True)
    if dataset.skipped:
        (args.out / "skipped.json").write_text(json.dumps(dataset.skipped, indent=1))
    train, val, test = split_by_game(dataset, tuple(args.split), seed=args.seed)
    print(f"{len(dataset)} decisions ({len(dataset.game_ids())} games): "
          f"train {len(train)}, val {len(val)}, test {len(test)}; skipped {len(dataset.skipped)} games", flush=True)
    loader = lambda ds, shuffle: DataLoader(ds, batch_size=args.batch, shuffle=shuffle, drop_last=shuffle,
                                            num_workers=args.workers, pin_memory=device.type == "cuda",
                                            persistent_workers=args.workers > 0)
    train_loader, val_loader, test_loader = loader(train, True), loader(val, False), loader(test, False)

    cfg = ModelConfig(window=args.window, layers=args.layers, dim=args.dim, heads=args.heads,
                      dropout=args.dropout, pair_bias=args.pair_bias,
                      qk_norm=args.qk_norm, sandwich_norm=args.sandwich_norm, smolgen_cap=args.smolgen_cap)
    model = OpponentModel(cfg).to(device)
    if args.init is not None:
        init = torch.load(args.init, map_location="cpu")
        model.load_state_dict(init["model"])
        print(f"initialised from {args.init} (step {init.get('step')}, val {init.get('val')})", flush=True)
    muon_params, adam_params = param_groups(model)
    optimizers = [torch.optim.Muon(muon_params, lr=args.muon_lr, weight_decay=args.weight_decay,
                                   adjust_lr_fn="match_rms_adamw"),
                  torch.optim.AdamW(adam_params, lr=args.adam_lr, weight_decay=args.weight_decay)]
    steps = args.max_steps or int(args.epochs * len(train_loader))
    budget = None if args.max_minutes is None else 60 * args.max_minutes
    bases = [[g["lr"] for g in o.param_groups] for o in optimizers]

    def set_lr(step, elapsed):
        progress = step / max(steps, 1)
        if budget is not None:
            progress = max(progress, elapsed / budget)
        factor = min(1.0, (step + 1) / args.warmup) * 0.5 * (1 + math.cos(math.pi * min(1.0, progress)))
        for o, base in zip(optimizers, bases):
            for g, lr in zip(o.param_groups, base):
                g["lr"] = lr * factor
    params = sum(x.numel() for x in model.parameters())
    config = dict(vars(args), model=cfg.to_dict(), parameters=params, steps=steps,
                  data=str(args.data), cache=str(args.cache), out=str(args.out))
    (args.out / "config.json").write_text(json.dumps(config, indent=1, default=str))
    print(f"{params / 1e6:.2f}M parameters, {steps} steps on {device}"
          + (f", at most {args.max_minutes:g} min" if budget else ""), flush=True)

    precision = args.precision
    if precision == "auto":
        precision = {"mps": "bf16", "cuda": "bf16"}.get(device.type, "fp32")
    if precision == "fp32":
        autocast = torch.autocast("cpu", enabled=False)
    else:
        autocast = torch.autocast(device.type, dtype=torch.bfloat16 if precision == "bf16" else torch.float16)
    scaler = torch.amp.GradScaler(device.type, enabled=precision == "fp16")
    print(f"precision {precision}, batch {args.batch}", flush=True)
    log = (args.out / "metrics.jsonl").open("a")
    best, step, started = float("inf"), 0, time.time()
    # running train stats over the last --log-every steps (synced to the CPU only then)
    run = dict(loss=torch.zeros((), device=device), top1=torch.zeros((), device=device),
               uniform=torch.zeros((), device=device), gnorm=torch.zeros((), device=device), n=0)
    bar = tqdm(total=steps, desc="train", unit="step", dynamic_ncols=True, smoothing=0.05)
    last_t, last_step = time.time(), 0

    def gpu_gb():
        if device.type == "mps":
            return f"{torch.mps.driver_allocated_memory() / 2**30:.1f}G"
        if device.type == "cuda":
            return f"{torch.cuda.max_memory_allocated() / 2**30:.1f}G"
        return "-"

    def emit(row):
        line = (f"[{row['kind']} step {row['step']}] val nll {row['val_nll']:.4f} "
                f"(uniform {row['val_uniform_nll']:.3f})  top1 {row['val_top1']:.3f}  "
                f"top5 {row['val_top5']:.3f}  train loss {row['train_loss']:.4f}  "
                f"{row['seconds'] / 60:.1f} min")
        bar.write(line)
        log.write(json.dumps(row) + "\n")
        log.flush()

    train_loss = float("nan")
    bad_steps = 0
    model.train()
    while step < steps:
        for batch in train_loader:
            b = batch_to(batch, device)
            with autocast:
                logits = model(b["views"], b["moves"], b["legal"])
            loss = torch.nn.functional.cross_entropy(logits.float(), b["target"])
            for o in optimizers:
                o.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            for o in optimizers:
                scaler.unscale_(o)
            gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            set_lr(step, time.time() - started)
            for o in optimizers:
                scaler.step(o)
            scaler.update()
            step += 1
            # one CPU sync per step; cheap next to a 10-layer forward/backward
            if torch.isfinite(loss.detach()) and torch.isfinite(gnorm):
                bad_steps = 0
            else:
                bad_steps += 1
                if bad_steps >= args.nan_patience:
                    bar.close()
                    raise SystemExit(
                        f"stopping: loss/grad non-finite for {bad_steps} steps in a row (step {step}). "
                        f"best.pt holds the last good checkpoint; restart with --init {args.out / 'best.pt'} "
                        f"and --precision bf16 or fp32.")
                continue
            with torch.no_grad():
                run["loss"] += loss.detach()
                run["top1"] += (logits.argmax(-1) == b["target"]).float().mean()
                run["uniform"] += torch.log(b["legal"].sum(-1).float()).mean()
                run["gnorm"] += gnorm.detach().float()
                run["n"] += 1
            if budget is not None and time.time() - started >= budget:
                steps = step   # final validation below, then stop
                bar.total = steps
            if step % args.log_every == 0 or step == steps:
                n = run["n"]
                train_loss = run["loss"].item() / n
                now = time.time()
                rate = (step - last_step) * args.batch / max(now - last_t, 1e-9)
                last_t, last_step = now, step
                bar.set_postfix(loss=f"{train_loss:.3f}", uni=f"{run['uniform'].item() / n:.2f}",
                                top1=f"{run['top1'].item() / n:.3f}", gnorm=f"{run['gnorm'].item() / n:.2f}",
                                lr=f"{optimizers[0].param_groups[0]['lr']:.2e}", ex_s=f"{rate:.0f}",
                                pass_=f"{step / max(len(train_loader), 1):.2f}", gpu=gpu_gb(),
                                refresh=False)
                bar.update(step - bar.n)
                for k in ("loss", "top1", "uniform", "gnorm"):
                    run[k].zero_()
                run["n"] = 0
            full = step % args.eval_every == 0 or step == steps
            if not full and args.quick_eval_every and step % args.quick_eval_every == 0:
                metrics = evaluate(model, val_loader, device, max_batches=args.quick_eval_batches,
                                   autocast=autocast, desc="quick val")
                emit(dict(kind="quick", step=step, train_loss=train_loss, seconds=time.time() - started,
                          **{"val_" + k: v for k, v in metrics.items()}))
            if full:
                metrics = evaluate(model, val_loader, device, autocast=autocast, desc="val")
                row = dict(kind="full", step=step, train_loss=train_loss, seconds=time.time() - started,
                           **{"val_" + k: v for k, v in metrics.items()})
                emit(row)
                if metrics["nll"] < best:
                    best = metrics["nll"]
                    torch.save(dict(model=model.state_dict(), config=cfg.to_dict(), step=step,
                                    val=metrics), args.out / "best.pt")
            if step >= steps:
                break
    bar.close()

    checkpoint = torch.load(args.out / "best.pt", map_location=device)
    model.load_state_dict(checkpoint["model"])
    temperature = fit_temperature(model, val_loader, device, autocast)
    result = dict(best_step=checkpoint["step"], temperature=temperature, precision=precision,
                  val=evaluate(model, val_loader, device, temperature, autocast=autocast, desc="val"),
                  test=evaluate(model, test_loader, device, temperature, autocast=autocast, desc="test"),
                  test_untempered=evaluate(model, test_loader, device, autocast=autocast, desc="test"))
    checkpoint["temperature"] = temperature
    torch.save(checkpoint, args.out / "best.pt")
    (args.out / "result.json").write_text(json.dumps(result, indent=1))
    print(json.dumps(result, indent=1), flush=True)
    return result


if __name__ == "__main__":
    main()
