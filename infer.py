#!/usr/bin/env python3
"""Purify one image or a directory of images with RSDR."""
import argparse
import hashlib
import json
from pathlib import Path

import torch
from PIL import Image
from torchvision import transforms
from torchvision.utils import save_image

from diffusion import sample
from model import TextEncoder, load_adapter, load_model

ROOT = Path(__file__).resolve().parent
EXTENSIONS = {'.png', '.jpg', '.jpeg', '.bmp', '.webp'}


def image_seed(name, seed):
    return int.from_bytes(hashlib.sha256(f'{seed}:{name}'.encode()).digest()[:8], 'big') % (2**63 - 1)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True, help='Single image or directory (non-recursive).')
    parser.add_argument('--output', type=Path, default=Path('outputs/purified'))
    parser.add_argument('--base', type=Path, default=ROOT / 'weights/backbone.ckpt')
    parser.add_argument('--adapter', type=Path, default=ROOT / 'weights/rsdr_step15000.pt')
    parser.add_argument('--text-encoder', type=Path, default=ROOT / 'weights/Qwen3-1.7B')
    parser.add_argument('--steps', type=int, default=25)
    parser.add_argument('--guidance', type=float, default=4.0)
    parser.add_argument('--prompt', default='')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--resolution', type=int, default=512)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--overwrite', action='store_true')
    parser.add_argument('--dry-run', action='store_true', help='Validate files without loading models.')
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    if args.steps < 1 or args.resolution < 16 or args.resolution % 16 or not 0 <= args.seed < 2**32:
        raise ValueError('Steps must be positive, resolution a multiple of 16, seed in [0, 2**32)')
    source = args.input.expanduser().resolve()
    images = [source] if source.is_file() else sorted(source.iterdir()) if source.is_dir() else []
    images = [p for p in images if p.is_file() and p.suffix.lower() in EXTENSIONS]
    if not images:
        raise ValueError(f'No supported input images found in {source}')
    output = args.output.expanduser().resolve()
    # Preserve the extension before .png to distinguish a.jpg from a.png.
    targets = [output / (p.name if p.suffix.lower() == '.png' else p.name + '.png') for p in images]
    if len({p.name.casefold() for p in targets}) != len(targets):
        raise ValueError('Input names would produce duplicate output filenames')
    if any(p.resolve() in {image.resolve() for image in images} for p in targets):
        raise ValueError('Output paths must not overwrite input images')
    if not args.overwrite and any(p.exists() for p in targets):
        raise FileExistsError('Output already exists; use another directory or --overwrite')
    for path in (args.base, args.adapter):
        if not path.is_file():
            raise FileNotFoundError(path)
    if not (args.text_encoder / 'config.json').is_file():
        raise FileNotFoundError(f'Incomplete text encoder directory: {args.text_encoder}')
    for path in images:
        with Image.open(path) as image:
            image.verify()
    if args.dry_run:
        print(f'Dry run passed: {len(images)} images; models were not loaded.')
        return
    device = torch.device(args.device)
    if device.type not in {'cuda', 'cpu'}:
        raise ValueError('Supported devices: cuda:N or cpu')
    if device.type == 'cuda':
        torch.cuda.set_device(device)
        if not torch.cuda.is_bf16_supported():
            raise RuntimeError('CUDA inference requires bfloat16 support')
    dtype = torch.float16 if device.type == 'cuda' else torch.float32
    torch.manual_seed(args.seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    model = load_model(args.base, device, dtype)
    load_adapter(model, args.adapter)
    encoder = TextEncoder(args.text_encoder, model.txt_embed_dim, model.txt_max_length, device, dtype)
    condition, uncondition = encoder([args.prompt]), encoder([''])
    transform = transforms.Compose([
        transforms.Resize((args.resolution, args.resolution)), transforms.ToTensor(),
        transforms.Normalize([0.5] * 3, [0.5] * 3),
    ])
    output.mkdir(parents=True, exist_ok=True)
    records = []
    with torch.no_grad():
        for index, (path, target) in enumerate(zip(images, targets), 1):
            with Image.open(path) as image:
                reference = transform(image.convert('RGB')).unsqueeze(0).to(device, dtype=dtype)
            seed = image_seed(path.name, args.seed)
            noise = torch.randn(reference.shape, device=device, dtype=dtype,
                                generator=torch.Generator(device=device).manual_seed(seed))
            result = sample(model, reference, noise, condition, uncondition, args.steps, args.guidance)
            pixels = ((result + 1) / 2).clamp(0, 1)
            if not torch.isfinite(pixels).all():
                raise RuntimeError(f'Non-finite pixels for {path.name}')
            save_image(pixels.float()[0], target)
            records.append(dict(input=path.name, output=target.name, seed=seed))
            print(f'[{index}/{len(images)}] {target}', flush=True)
    report = dict(images=records, prompt=args.prompt, steps=args.steps, guidance=args.guidance,
                  resolution=args.resolution, device=str(device), dtype=str(dtype))
    (output / 'inference.json').write_text(json.dumps(report, indent=2) + '\n')


if __name__ == '__main__':
    main()
