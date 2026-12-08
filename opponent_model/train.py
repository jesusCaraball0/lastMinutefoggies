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
def evaluate(model, loader, device, temperature=1.0, max_batches=None):
    model.eval()
    total = dict(n=0, nll=0.0, uniform_nll=0.0, top1=0, top5=0)
    for i, batch in enumerate(loader):
        if max_batches is not None and i >= max_batches:
            break
        b = batch_to(batch, device)
        logits = model(b["views"], b["moves"], b["legal"]) / temperature
        logp = torch.log_softmax(logits, -1)
        target = b["target"]
        total["nll"] += -logp.gather(1, target[:, None]).sum().item()
        total["uniform_nll"] += torch.log(b["legal"].sum(-1).float()).sum().item()
        top = logits.topk(5, -1).indices
        total["top1"] += (top[:, 0] == target).sum().item()
        total["top5"] += (top == target[:, None]).any(-1).sum().item()
        total["n"] += len(target)
    n = max(total["n"], 1)
    model.train()
    return dict(n=total["n"], nll=total["nll"] / n, uniform_nll=total["uniform_nll"] / n,
                top1=total["top1"] / n, top5=total["top5"] / n)


@torch.no_grad()
def fit_temperature(model, loader, device):
    """Temperature minimising validation log-loss (golden-section on log T)."""
    model.eval()
    logits, targets = [], []
    for batch in loader:
        b = batch_to(batch, device)
        logits.append(model(b["views"], b["moves"], b["legal"]).cpu())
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
    p.add_argument("--split", type=float, nargs=3, default=(0.9, 0.05, 0.05))
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--epochs", type=float, default=10)
    p.add_argument("--batch", type=int, default=128,
                   help="one training step of the 10-layer model needs ~1.9 GB at 128 and ~6.1 GB "
                        "at 512 (measured, CPU); on a Mac that is shared with system RAM")
    p.add_argument("--muon-lr", type=float, default=0.01)
    p.add_argument("--adam-lr", type=float, default=1.5e-4)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--warmup", type=int, default=500, help="warmup steps")
    p.add_argument("--eval-every", type=int, default=2000, help="steps between validations")
    p.add_argument("--workers", type=int, default=2,
                   help="DataLoader worker processes (each holds a copy of the dataset on macOS)")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else
                   "mps" if torch.backends.mps.is_available() else "cpu")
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
                      dropout=args.dropout, pair_bias=args.pair_bias)
    model = OpponentModel(cfg).to(device)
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

    autocast = (torch.autocast(device.type, dtype=torch.bfloat16) if device.type == "cuda"
                else torch.autocast("cpu", enabled=False))
    log = (args.out / "metrics.jsonl").open("a")
    best, step, started = float("inf"), 0, time.time()
    model.train()
    while step < steps:
        for batch in train_loader:
            b = batch_to(batch, device)
            with autocast:
                logits = model(b["views"], b["moves"], b["legal"])
            loss = torch.nn.functional.cross_entropy(logits, b["target"])
            for o in optimizers:
                o.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            set_lr(step, time.time() - started)
            for o in optimizers:
                o.step()
            step += 1
            if budget is not None and time.time() - started >= budget:
                steps = step   # final validation below, then stop
            if step % 50 == 0:
                print(f"step {step}/{steps} loss {loss.item():.4f} {time.time() - started:.0f}s", flush=True)
            if step % args.eval_every == 0 or step == steps:
                metrics = evaluate(model, val_loader, device)
                row = dict(step=step, train_loss=loss.item(), seconds=time.time() - started,
                           **{"val_" + k: v for k, v in metrics.items()})
                print(json.dumps(row), flush=True)
                log.write(json.dumps(row) + "\n")
                log.flush()
                if metrics["nll"] < best:
                    best = metrics["nll"]
                    torch.save(dict(model=model.state_dict(), config=cfg.to_dict(), step=step,
                                    val=metrics), args.out / "best.pt")
            if step >= steps:
                break

    checkpoint = torch.load(args.out / "best.pt", map_location=device)
    model.load_state_dict(checkpoint["model"])
    temperature = fit_temperature(model, val_loader, device)
    result = dict(best_step=checkpoint["step"], temperature=temperature,
                  val=evaluate(model, val_loader, device, temperature),
                  test=evaluate(model, test_loader, device, temperature),
                  test_untempered=evaluate(model, test_loader, device))
    checkpoint["temperature"] = temperature
    torch.save(checkpoint, args.out / "best.pt")
    (args.out / "result.json").write_text(json.dumps(result, indent=1))
    print(json.dumps(result, indent=1), flush=True)
    return result


if __name__ == "__main__":
    main()
