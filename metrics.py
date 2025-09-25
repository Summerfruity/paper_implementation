#
# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use 
# under the terms of the LICENSE.md file.
#
# For inquiries contact  george.drettakis@inria.fr
#

from pathlib import Path
import os
from PIL import Image
import torch
import torchvision.transforms.functional as tf
from utils.loss_utils import ssim
from lpipsPyTorch import lpips
import json
from tqdm import tqdm
from utils.image_utils import psnr
from argparse import ArgumentParser, Namespace


def _parse_cfg(scene_dir: Path):
    cfg_path = scene_dir / "cfg_args"
    if not cfg_path.exists():
        return None
    try:
        content = cfg_path.read_text()
        cfg = eval(content, {"Namespace": Namespace})
        return cfg
    except Exception:
        return None


def _tensor_from_image(image_path: Path):
    image = Image.open(image_path)
    return tf.to_tensor(image).unsqueeze(0)[:, :3, :, :].cuda()


def _resolve_dataset_image(base_path: Path, rel_path: str, extension: str = ".png") -> Path:
    candidates = []
    seen = set()

    def add_candidate(rel_candidate: str):
        if rel_candidate not in seen:
            seen.add(rel_candidate)
            candidates.append(base_path / rel_candidate)

    if rel_path.endswith(extension):
        add_candidate(rel_path)
    else:
        add_candidate(rel_path + extension)
        add_candidate(rel_path)

    if "/" in rel_path:
        prefix, suffix = rel_path.split("/", 1)
        if prefix == "train":
            alt = f"test/{suffix}"
            if alt.endswith(extension):
                add_candidate(alt)
            else:
                add_candidate(alt + extension)
                add_candidate(alt)
        elif prefix == "test":
            alt = f"train/{suffix}"
            if alt.endswith(extension):
                add_candidate(alt)
            else:
                add_candidate(alt + extension)
                add_candidate(alt)

    for candidate in candidates:
        if candidate.exists():
            return candidate

    raise FileNotFoundError(f"Could not locate dataset image for {rel_path}")


def _collect_gt_images(dataset_root: Path, split: str, view_type: str, count: int):
    gts = []
    names = []
    if view_type == "renders_novel":
        transform_file = dataset_root / ("transform_train.json" if split == "train" else "transform_test.json")
        with open(transform_file) as f:
            frames = json.load(f)["frames"]
        if split == "train":
            selected = frames[::2]
        else:
            selected = frames[1::2]
        selected = selected[:count]
        for frame in selected:
            rel = frame["file_path"]
            gt_path = _resolve_dataset_image(dataset_root, rel)
            gts.append(_tensor_from_image(gt_path))
            names.append(Path(gt_path).name)
    else:
        subdir = dataset_root / ("train" if split == "train" else "test")
        gt_files = sorted(subdir.glob("*.png"))[:count]
        for gt_file in gt_files:
            gts.append(_tensor_from_image(gt_file))
            names.append(gt_file.name)
    return gts, names


def readImages(renders_dir: Path, dataset_root: Path, split: str):
    renders = []
    image_names = []
    render_files = sorted(os.listdir(renders_dir))
    for fname in render_files:
        render_path = renders_dir / fname
        renders.append(_tensor_from_image(render_path))
        image_names.append(fname)

    gt_images, gt_names = _collect_gt_images(dataset_root, split, renders_dir.name, len(render_files))

    if len(gt_images) != len(renders):
        raise RuntimeError("Mismatch between number of renders and GT images")

    return renders, gt_images, image_names, gt_names

def evaluate(model_paths):

    full_dict = {}
    per_view_dict = {}
    full_dict_polytopeonly = {}
    per_view_dict_polytopeonly = {}
    print("")

    for scene_dir in model_paths:
        try:
            scene_path = Path(scene_dir)
            cfg = _parse_cfg(scene_path)
            dataset_root = None
            dataset_split = "test"
            if cfg is not None:
                source_path = getattr(cfg, "source_path", None)
                if source_path is not None:
                    dataset_root = Path(source_path)
            if dataset_root is None:
                dataset_root = Path(scene_path) / ".."  # fallback

            print("Scene:", scene_dir)
            full_dict[scene_dir] = {}
            per_view_dict[scene_dir] = {}
            full_dict_polytopeonly[scene_dir] = {}
            per_view_dict_polytopeonly[scene_dir] = {}

            test_dir = Path(scene_dir) / dataset_split

            for method in os.listdir(test_dir):
                print("Method:", method)

                full_dict[scene_dir][method] = {}
                per_view_dict[scene_dir][method] = {}
                full_dict_polytopeonly[scene_dir][method] = {}
                per_view_dict_polytopeonly[scene_dir][method] = {}

                method_dir = test_dir / method
                renders_dir = method_dir / "renders_novel"
                renders, gts, image_names, gt_names = readImages(renders_dir, dataset_root, dataset_split)
                ssims = []
                psnrs = []
                lpipss = []
                print(len(renders))
                print(len(gts))

                for idx in tqdm(range(len(renders)), desc="Metric evaluation progress"):
                    ssims.append(ssim(renders[idx], gts[idx]))
                    psnrs.append(psnr(renders[idx], gts[idx]))
                    lpipss.append(lpips(renders[idx], gts[idx], net_type='vgg'))

                print("  SSIM : {:>12.7f}".format(torch.tensor(ssims).mean(), ".5"))
                print("  PSNR : {:>12.7f}".format(torch.tensor(psnrs).mean(), ".5"))
                print("  LPIPS: {:>12.7f}".format(torch.tensor(lpipss).mean(), ".5"))
                print("")

                full_dict[scene_dir][method].update({"SSIM": torch.tensor(ssims).mean().item(),
                                                        "PSNR": torch.tensor(psnrs).mean().item(),
                                                        "LPIPS": torch.tensor(lpipss).mean().item()})
                per_view_dict[scene_dir][method].update({"SSIM": {name: ssim for ssim, name in zip(torch.tensor(ssims).tolist(), image_names)},
                                                            "PSNR": {name: psnr for psnr, name in zip(torch.tensor(psnrs).tolist(), image_names)},
                                                            "LPIPS": {name: lp for lp, name in zip(torch.tensor(lpipss).tolist(), image_names)}})

            with open(scene_dir + "/results.json", 'w') as fp:
                json.dump(full_dict[scene_dir], fp, indent=True)
            with open(scene_dir + "/per_view.json", 'w') as fp:
                json.dump(per_view_dict[scene_dir], fp, indent=True)
        except Exception as e:
            print("Unable to compute metrics for model", scene_dir)
            print(e)

if __name__ == "__main__":
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)

    # Set up command line argument parser
    parser = ArgumentParser(description="Training script parameters")
    parser.add_argument('--model_paths', '-m', required=True, nargs="+", type=str, default=[])
    args = parser.parse_args()
    evaluate(args.model_paths)
