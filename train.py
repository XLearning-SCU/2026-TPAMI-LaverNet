"""Train the 32-channel recurrent LaverNet on TUD-Common or TUD-Weather."""
import argparse
import os
import random
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, DistributedSampler

from data.video_tud_train import TUDTrainDataset, TUDWeatherTrainDataset
from models.network_lavernet_release import LaverNet


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", required=True, choices=("common", "weather"))
    p.add_argument("--root", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--iterations", type=int, default=600000)
    p.add_argument("--batch-size", type=int, default=2, help="Clips per GPU")
    p.add_argument("--crop-size", type=int, default=256)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--save-every", type=int, default=20000)
    p.add_argument("--resume", type=Path, help="Training checkpoint including Adam state")
    args = p.parse_args()
    if min(args.iterations, args.batch_size, args.save_every, args.crop_size) < 1 or args.crop_size % 4:
        p.error("Use positive sizes and a crop size divisible by four.")
    device = int(os.environ.get("LOCAL_RANK", 0))
    torch.cuda.set_device(device)
    distributed = int(os.environ.get("WORLD_SIZE", 1)) > 1
    if distributed:
        dist.init_process_group("nccl")
    rank = dist.get_rank() if distributed else 0
    random.seed(42 + rank)
    np.random.seed(42 + rank)
    torch.manual_seed(42 + rank)
    root = args.root / "train"
    meta = Path(__file__).parent / "data" / "meta_info" / f"meta_info_tud_{args.dataset}_train.txt"
    if args.dataset == "common":
        dataset = TUDTrainDataset(root / "DAVIS", root / "DAVIS", meta, 12, "05d", "jpg", gt_size=args.crop_size)
    else:
        dataset = TUDWeatherTrainDataset(root / "input", root / "GT", meta, 12, "04d", "png", gt_size=args.crop_size)
    sampler = DistributedSampler(dataset) if distributed else None
    loader = DataLoader(dataset, batch_size=args.batch_size, sampler=sampler, shuffle=sampler is None,
                        num_workers=args.workers, pin_memory=True)
    net = LaverNet(num_feats=32).cuda(device)
    optimizer = torch.optim.Adam(net.parameters(), lr=2e-4, betas=(0.9, 0.99))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=600000, eta_min=1e-7)
    step = 0
    if args.resume:
        state = torch.load(args.resume, map_location="cpu")
        net.load_state_dict({k.removeprefix("module."): v for k, v in state["model_state_dict"].items()})
        optimizer.load_state_dict(state["optimizer_state_dict"])
        if "scheduler_state_dict" in state:
            scheduler.load_state_dict(state["scheduler_state_dict"])
            step = state["iteration"]
        else:
            # Original checkpoints store the zero-based index of the completed update.
            scheduler.step(state["iteration"])
            step = state["iteration"] + 1
    model = DistributedDataParallel(net, device_ids=[device]) if distributed else net
    args.output.mkdir(parents=True, exist_ok=True)
    epoch = step // len(loader)
    while step < args.iterations:
        if sampler is not None:
            sampler.set_epoch(epoch)
        for batch in loader:
            x, target = batch["lq"].cuda(device), batch["gt"].cuda(device)
            optimizer.zero_grad(set_to_none=True)
            loss = ((model(x) - target).square() + 1e-12).sqrt().mean()
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite loss at iteration {step + 1}")
            loss.backward()
            optimizer.step()
            scheduler.step(step)
            step += 1
            if rank == 0 and (step == 1 or step % 100 == 0 or step == args.iterations):
                print(f"iteration={step} loss={loss.item():.6f}", flush=True)
            if rank == 0 and (step % args.save_every == 0 or step == args.iterations):
                path = args.output / f"checkpoint_{step}.pth"
                temporary = path.with_suffix(".tmp")
                torch.save(dict(iteration=step, model_state_dict=net.state_dict(),
                                optimizer_state_dict=optimizer.state_dict(),
                                scheduler_state_dict=scheduler.state_dict()), temporary)
                temporary.replace(path)
            if step == args.iterations:
                break
        epoch += 1
    if distributed:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
