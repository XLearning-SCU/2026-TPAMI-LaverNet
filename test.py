import argparse
import logging
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from torchvision.utils import save_image

from data.video_testset import VideoRecurrentTestDataset
from models.network_lavernet_release import LaverNet
from pyiqa import create_metric


def load_checkpoint(model, checkpoint_path, map_location):
    checkpoint = torch.load(checkpoint_path, map_location=map_location)
    state_dict = checkpoint.get("model_state_dict", checkpoint)
    clean_state_dict = {
        key[7:] if key.startswith("module.") else key: value
        for key, value in state_dict.items()
    }
    model.load_state_dict(clean_state_dict, strict=True)


def validate_paired_dataset(lq_root, gt_root):
    lq_root = Path(lq_root)
    gt_root = Path(gt_root)
    lq_folders = sorted(path.name for path in lq_root.iterdir() if path.is_dir())
    gt_folders = sorted(path.name for path in gt_root.iterdir() if path.is_dir())
    if lq_folders != gt_folders:
        raise RuntimeError("LQ and GT sequence names do not match")

    total_frames = 0
    for folder in lq_folders:
        lq_frames = sorted(path.name for path in (lq_root / folder).iterdir() if path.is_file())
        gt_frames = sorted(path.name for path in (gt_root / folder).iterdir() if path.is_file())
        if lq_frames != gt_frames:
            raise RuntimeError(f"LQ and GT frame names do not match in {folder}")
        total_frames += len(lq_frames)
    return len(lq_folders), total_frames


def main():
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dataroot-lq", "--lq", dest="lq", type=Path)
    mode.add_argument("--weather-root", type=Path, help="TUD_Weather/test directory")
    parser.add_argument("--dataroot-gt", "--gt", dest="gt", type=Path)
    parser.add_argument("--name", help="Result label for a single paired test")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--save-dir", type=Path, help="Optionally save restored PNGs by sequence")
    parser.add_argument("--log", help="Optionally also write results to a log file")
    args = parser.parse_args()
    if (args.lq is None) != (args.gt is None):
        parser.error("Provide --dataroot-lq and --dataroot-gt together.")
    if args.weather_root and args.name:
        parser.error("--name applies only to a single paired test.")
    if not torch.cuda.is_available():
        parser.error("The released recurrent model requires a CUDA device.")

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
        handlers=[
            *([logging.FileHandler(args.log)] if args.log else []),
            logging.StreamHandler(),
        ],
    )

    variant = "Weather" if args.weather_root else "Common"
    checkpoint = args.checkpoint or Path(__file__).resolve().parent / "pretrain_models" / f"LaverNet_TUD{variant}.pth"
    if args.weather_root:
        for name in ("RainMotion", "KITTISnow"):
            root = args.weather_root / name
            evaluate(root / f"Main_{name}", root / f"GT_{name}", checkpoint, name,
                     args.save_dir / name if args.save_dir else None)
    else:
        evaluate(args.lq, args.gt, checkpoint, args.name or args.lq.resolve().name, args.save_dir)


def evaluate(dataroot_lq, dataroot_gt, checkpoint_path, name, save_dir):
    device = torch.device("cuda")
    logging.info("device=%s", device)
    logging.info("checkpoint=%s", checkpoint_path)
    logging.info("lq=%s", dataroot_lq)
    logging.info("gt=%s", dataroot_gt)

    sequence_count, frame_count = validate_paired_dataset(dataroot_lq, dataroot_gt)
    logging.info("validated sequences=%d frames=%d", sequence_count, frame_count)
    dataset = VideoRecurrentTestDataset(dataroot_lq=dataroot_lq, dataroot_gt=dataroot_gt)
    loader = DataLoader(
        dataset=dataset,
        batch_size=1,
        shuffle=False,
        num_workers=0,
        pin_memory=True,
    )
    logging.info("folders=%d", len(dataset))

    model = LaverNet(num_feats=32).to(device)
    load_checkpoint(model, checkpoint_path, map_location=device)
    model.eval()

    psnr_model = create_metric("psnr", metric_mode="FR")
    ssim_model = create_metric("ssim", metric_mode="FR")

    metric_results = []
    total_runtime = 0.0
    with torch.no_grad():
        for batch in loader:
            data = batch["lq"].to(device)
            target = batch["gt"].to(device)
            folder = batch["folder"][0]
            _, _, _, height, width = data.size()
            window_size = 4
            height_pad = (window_size - height % window_size) if height % window_size else 0
            width_pad = (window_size - width % window_size) if width % window_size else 0
            if height_pad:
                data = torch.cat(
                    [data, torch.flip(data[:, :, :, -height_pad:, :], [3])], dim=3
                )
            if width_pad:
                data = torch.cat(
                    [data, torch.flip(data[:, :, :, :, -width_pad:], [4])], dim=4
                )

            if device.type == "cuda":
                torch.cuda.synchronize()
            start = time.time()
            output = model(data)
            if device.type == "cuda":
                torch.cuda.synchronize()
            total_runtime += time.time() - start

            output = output[:, :, :, :height, :width]
            if save_dir:
                (save_dir / folder).mkdir(parents=True, exist_ok=True)
            psnr_values = []
            ssim_values = []
            for index in range(output.size(1)):
                prediction = output[:, index].cpu().clamp_(0, 1)
                if save_dir:
                    filename = Path(batch["lq_path"][index][0]).stem + ".png"
                    save_image(prediction[0], save_dir / folder / filename)
                ground_truth = target[:, index].cpu()
                psnr_values.append(psnr_model(prediction, ground_truth).cpu().item())
                ssim_values.append(ssim_model(prediction, ground_truth).cpu().item())

            average_psnr = float(np.mean(psnr_values))
            average_ssim = float(np.mean(ssim_values))
            metric_results.append((folder, average_psnr, average_ssim))
            logging.info(
                "Folder: %s, Avg PSNR: %.4f dB, Avg SSIM: %.6f",
                folder,
                average_psnr,
                average_ssim,
            )

    overall_psnr = float(np.mean([result[1] for result in metric_results]))
    overall_ssim = float(np.mean([result[2] for result in metric_results]))
    logging.info("Overall Average PSNR: %.4f dB, SSIM: %.6f", overall_psnr, overall_ssim)
    logging.info("Total Runtime: %.6f", total_runtime)
    print(
        f"RESULT {name} PSNR={overall_psnr:.4f} "
        f"SSIM={overall_ssim:.6f} Runtime={total_runtime:.6f}"
    )


if __name__ == "__main__":
    main()
