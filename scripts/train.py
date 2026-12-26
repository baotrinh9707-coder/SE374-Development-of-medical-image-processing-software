import argparse
import csv
import math
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from src.datasets import make_dataset
from src.experiment import (TRAIN_ARCS, checkpoint_path, generator, load_config,
                            prepare_batch, select_device, set_seed, write_config)
from src.geometry import check_geometry
from src.metrics import psnr, training_loss
from src.models import LEARNED, make_model


def train(config, run_dir, variants=LEARNED, device="auto", *, skip_existing=False):
    device = select_device(device)
    print(f"Device: {device} | adjoint relative error: {check_geometry(device):.2e}", flush=True)
    train_data = make_dataset(config, "train")
    val_data = make_dataset(config, "validation")
    write_config(run_dir, config)
    arcs = torch.tensor(TRAIN_ARCS, dtype=torch.float32, device=device)
    seed = config["seed"]
    val_loader = DataLoader(val_data, batch_size=config["batch_size"])

    for variant in variants:
        path = checkpoint_path(run_dir, variant)
        history_path = Path(run_dir) / f"history_{variant}.csv"
        completed = 0
        if skip_existing and path.is_file() and history_path.is_file():
            with history_path.open(encoding="utf-8") as stream:
                completed = sum(1 for _ in csv.DictReader(stream))
        if completed == config["epochs"]:
            print(f"Reusing {path}", flush=True)
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        set_seed(seed)
        model = make_model(variant, config).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=config["lr"])
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=config["epochs"])
        order_rng = generator("cpu", seed + 1)
        train_rng = generator(device, seed + 2)
        loader = DataLoader(train_data, batch_size=config["batch_size"], shuffle=True, generator=order_rng)
        best = -math.inf
        records = []
        print(f"Training {variant} ({sum(p.numel() for p in model.parameters()):,} parameters)", flush=True)
        for epoch in range(config["epochs"]):
            model.train()
            total = 0.0
            for target in loader:
                target = target.to(device)
                ids = torch.randint(len(arcs), (len(target),), generator=train_rng, device=device)
                fbp, measured, op = prepare_batch(target, arcs[ids], config, train_rng, config["train_noise_probability"])
                opt.zero_grad(set_to_none=True)
                prediction = model(fbp, measured, op)
                loss = training_loss(prediction, target, op.arcs)
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"Nonfinite training loss in {variant}, epoch {epoch+1}")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
                opt.step()
                total += loss.item() * len(target)
            scheduler.step()
            model.eval()
            offset = 0
            val_total = 0.0
            val_rng = generator(device, seed + 3)
            with torch.no_grad():
                for target in val_loader:
                    target = target.to(device)
                    ids = torch.arange(offset, offset + len(target), device=device) % len(arcs)
                    fbp, measured, op = prepare_batch(target, arcs[ids], config, val_rng, 0.5)
                    prediction = model(fbp, measured, op).clamp(0, 1)
                    val_total += psnr(prediction, target).sum().item()
                    offset += len(target)
            val = val_total / len(val_data)
            if not math.isfinite(val):
                raise FloatingPointError(f"Nonfinite validation PSNR in {variant}")
            records.append({"epoch": epoch + 1, "train_loss": total / len(train_data), "validation_psnr": val})
            print(f"  {epoch+1}/{config['epochs']}  loss {total / len(train_data):.4f}  val PSNR {val:.2f} dB", flush=True)
            if val > best:
                best = val
                temporary = path.with_suffix(".tmp")
                torch.save({"state_dict": model.state_dict(), "config": config, "variant": variant,
                            "epoch": epoch + 1, "best_val_psnr": best}, temporary)
                temporary.replace(path)
            with history_path.open("w", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(records[0]))
                writer.writeheader()
                writer.writerows(records)


def main():
    parser = argparse.ArgumentParser(description="Train the limited-angle CT ablations.")
    parser.add_argument("--config", default="configs/phantom.yaml")
    parser.add_argument("--run-dir", default="runs/phantom")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--variants", nargs="+", choices=LEARNED, default=LEARNED)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--skip-existing", action="store_true")
    args = parser.parse_args()
    train(load_config(args.config, smoke=args.smoke), args.run_dir, args.variants,
          args.device, skip_existing=args.skip_existing)


if __name__ == "__main__":
    main()
