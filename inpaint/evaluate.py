"""Score inpainting quality with PSNR, SSIM and LPIPS.

Every image gets the same QuickDraw masks (fixed seeds), so two checkpoints
are compared on exactly the same holes. A trivial baseline, filling each hole
with the average colour of the visible pixels, shows what "no learning" scores.

Example:
    python evaluate.py --images app/static/random_images \
        --masks-dir /path/to/quickdraw \
        --checkpoint finetuned=app/static/models/model.state_dict.pth \
        --checkpoint pretrained=/path/to/model_no_sigmoid_lr_all_50.pth
"""
import argparse
import json
import os

import lpips
import numpy as np
import torch
from PIL import Image
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

from inpaint import make_inpainter
from inpaint.data import _MaskGenerator

SIZE = 256


def load_image(path):
    """Load an image as a float array of shape (3, 256, 256) in [0, 1]."""
    image = Image.open(path).convert('RGB').resize((SIZE, SIZE))
    return np.asarray(image, dtype=np.float32).transpose(2, 0, 1) / 255.0


def make_masks(masks_dir, n_images, masks_per_image, seed):
    """Build the same list of masks every run. 1 = visible, 0 = hole."""
    generator = _MaskGenerator(masks_dir)
    masks = []
    for i in range(n_images * masks_per_image):
        mask = generator((SIZE, SIZE), seed=seed + i)
        masks.append(np.repeat(mask[None], 3, axis=0))
    return masks


def mean_colour_fill(image, mask):
    """Baseline: paint the hole with the average colour of the visible pixels."""
    visible = mask.astype(bool)
    colour = np.array([image[c][visible[c]].mean() for c in range(3)])
    return np.where(mask, image, colour[:, None, None])


def score(result, image, lpips_model):
    """PSNR and SSIM on the whole 256x256 image, LPIPS from the AlexNet model."""
    psnr = peak_signal_noise_ratio(image, result, data_range=1.0)
    ssim = structural_similarity(image, result, data_range=1.0, channel_axis=0)
    to_tensor = lambda x: torch.tensor(x[None] * 2 - 1, dtype=torch.float32)
    with torch.no_grad():
        distance = lpips_model(to_tensor(result), to_tensor(image)).item()
    return psnr, ssim, distance


def evaluate(methods, images, masks, masks_per_image, lpips_model):
    """Average each metric for each method over every (image, mask) pair."""
    totals = {name: [] for name in methods}
    for i, image in enumerate(images):
        for j in range(masks_per_image):
            mask = masks[i * masks_per_image + j]
            for name, fill in methods.items():
                result = np.clip(fill(image, mask), 0, 1).astype(np.float32)
                totals[name].append(score(result, image, lpips_model))
    return {
        name: dict(zip(('psnr', 'ssim', 'lpips'), np.mean(rows, axis=0).round(4).tolist()))
        for name, rows in totals.items()
    }


def parse_args():
    parser = argparse.ArgumentParser(description='Score FaceRestore checkpoints.')
    parser.add_argument('--images', required=True, help='Folder of face images.')
    parser.add_argument('--masks-dir', required=True, help='Folder with QuickDraw .ndjson files.')
    parser.add_argument('--checkpoint', action='append', default=[], metavar='NAME=PATH',
                        help='A checkpoint to score; repeat to compare several.')
    parser.add_argument('--masks-per-image', type=int, default=4)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--out', help='Optional path to save the results as JSON.')
    return parser.parse_args()


def main():
    args = parse_args()
    paths = sorted(os.path.join(args.images, f) for f in os.listdir(args.images)
                   if f.lower().endswith(('.png', '.jpg', '.jpeg')))
    images = [load_image(p) for p in paths]
    masks = make_masks(args.masks_dir, len(images), args.masks_per_image, args.seed)
    hole_share = 1 - np.mean([m[0].mean() for m in masks])

    methods = {'mean-colour baseline': mean_colour_fill}
    for item in args.checkpoint:
        name, path = item.split('=', 1)
        inpainter = make_inpainter(path)
        methods[name] = lambda image, mask, f=inpainter: f(np.where(mask, image, 0), mask)

    lpips_model = lpips.LPIPS(net='alex', verbose=False)
    results = evaluate(methods, images, masks, args.masks_per_image, lpips_model)

    print(f'\n{len(images)} images x {args.masks_per_image} masks, '
          f'holes cover {hole_share:.0%} of the image on average\n')
    print(f'{"method":<24}{"PSNR (dB) ↑":>12}{"SSIM ↑":>9}{"LPIPS ↓":>9}')
    for name, m in results.items():
        print(f'{name:<24}{m["psnr"]:>12.2f}{m["ssim"]:>9.3f}{m["lpips"]:>9.3f}')

    if args.out:
        with open(args.out, 'w') as f:
            json.dump({'images': len(images), 'masks_per_image': args.masks_per_image,
                       'seed': args.seed, 'hole_share': round(float(hole_share), 4),
                       'results': results}, f, indent=2)


if __name__ == '__main__':
    main()
