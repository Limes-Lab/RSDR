#!/usr/bin/env python3
"""Single-device RSDR adapter training with plain PyTorch."""
import argparse
import json
import random
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from diffusion import FrequencyLoss, degrade, training_loss
from model import TextEncoder, adapter_parameters, adapter_state, load_adapter, load_model

ROOT = Path(__file__).resolve().parent
EXTENSIONS = {'.png', '.jpg', '.jpeg', '.bmp', '.webp'}


class Images(Dataset):
    def __init__(self, directory, resolution):
        self.paths = sorted(p for p in directory.rglob('*')
                            if p.is_file() and p.suffix.lower() in EXTENSIONS)
        if not self.paths:
            raise ValueError(f'No training images found in {directory}')
        self.transform = transforms.Compose([
            transforms.Resize(resolution), transforms.CenterCrop(resolution),
            transforms.ToTensor(), transforms.Normalize([0.5] * 3, [0.5] * 3),
        ])

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        path = self.paths[index]
        caption = path.with_suffix('.txt')
        prompt = caption.read_text(encoding='utf-8') if caption.is_file() else 'A high-quality photo of a human face.'
        with Image.open(path) as image:
            return self.transform(image.convert('RGB')), prompt


def batches(dataset, args, epoch=0, offset=0):
    while True:
        loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True,
                            num_workers=args.workers, pin_memory=args.device.startswith('cuda'),
                            generator=torch.Generator().manual_seed(args.seed + epoch))
        for index, batch in enumerate(loader):
            if index >= offset:
                yield batch, epoch, index + 1
        epoch += 1
        offset = 0


def save_checkpoint(path, model, optimizer, step, epoch, offset, args):
    data = dict(
        state_dict=adapter_state(model), optimizer=optimizer.state_dict(),
        step=step, epoch=epoch, offset=offset,
        rng=torch.get_rng_state(),
        cuda_rng=torch.cuda.get_rng_state(args.device) if args.device.startswith('cuda') else None,
        settings={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
    )
    temporary = path.with_suffix('.tmp')
    torch.save(data, temporary)
    temporary.replace(path)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True, help='Training image directory, searched recursively.')
    parser.add_argument('--output', type=Path, default=Path('outputs/train'))
    parser.add_argument('--base', type=Path, default=ROOT / 'weights/backbone.ckpt')
    parser.add_argument('--text-encoder', type=Path, default=ROOT / 'weights/Qwen3-1.7B')
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--adapter', type=Path, help='Optional adapter to initialize a new training run.')
    group.add_argument('--resume', type=Path, help='Resume a checkpoint saved by this train.py.')
    parser.add_argument('--steps', type=int, default=15000, help='Total optimizer steps, including resumed steps.')
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--accumulation', type=int, default=4)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--save-every', type=int, default=500)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--resolution', type=int, default=512)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--dry-run', action='store_true', help='Validate paths and images without loading models.')
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    if min(args.steps, args.batch_size, args.accumulation, args.save_every) < 1 or args.workers < 0 or args.lr <= 0:
        raise ValueError('Steps, batch size, accumulation, save interval and learning rate must be positive')
    if args.resolution < 16 or args.resolution % 16:
        raise ValueError('Resolution must be a positive multiple of 16')
    if not 0 <= args.seed < 2**32:
        raise ValueError('Seed must be in [0, 2**32)')
    for path in [args.base] + [p for p in (args.adapter, args.resume) if p is not None]:
        if not path.is_file():
            raise FileNotFoundError(path)
    if not (args.text_encoder / 'config.json').is_file():
        raise FileNotFoundError(f'Incomplete text encoder directory: {args.text_encoder}')
    dataset = Images(args.data, args.resolution)
    if args.dry_run:
        for path in dataset.paths:
            with Image.open(path) as image:
                image.verify()
        print(f'Dry run passed: {len(dataset)} training images; models were not loaded.')
        return
    if args.output.exists() and any(args.output.iterdir()) and args.resume is None:
        raise FileExistsError('Use an empty --output directory or --resume')
    device = torch.device(args.device)
    if device.type not in {'cuda', 'cpu'}:
        raise ValueError('Supported devices: cuda:N or cpu')
    if device.type == 'cuda':
        torch.cuda.set_device(device)
        if not torch.cuda.is_bf16_supported():
            raise RuntimeError('This training recipe requires a GPU with bfloat16 support')
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    model = load_model(args.base, device)
    model.requires_grad_(False)
    parameters = list(adapter_parameters(model).values())
    for parameter in parameters:
        parameter.requires_grad_(True)
    if args.adapter:
        load_adapter(model, args.adapter)
    encoder = TextEncoder(args.text_encoder, model.txt_embed_dim, model.txt_max_length,
                          device, torch.bfloat16 if device.type == 'cuda' else torch.float32)
    frequency = FrequencyLoss().to(device)
    optimizer = torch.optim.AdamW(parameters, lr=args.lr, betas=(0.9, 0.999), weight_decay=0.01)
    start, epoch, offset = 0, 0, 0
    if args.resume:
        checkpoint = torch.load(args.resume, map_location='cpu', weights_only=True)
        if 'optimizer' not in checkpoint or 'settings' not in checkpoint:
            raise ValueError('--resume requires a checkpoint saved by this minimal train.py; use --adapter for older weights')
        for key in ('batch_size', 'accumulation', 'seed', 'resolution', 'lr'):
            if checkpoint['settings'][key] != getattr(args, key):
                raise ValueError(f'Resume setting differs: {key}')
        load_adapter(model, args.resume)
        optimizer.load_state_dict(checkpoint['optimizer'])
        start, epoch, offset = checkpoint['step'], checkpoint['epoch'], checkpoint['offset']
    if start >= args.steps:
        raise ValueError('--steps must exceed the number of completed optimizer steps')
    unconditional = encoder([''])
    if args.resume:
        torch.set_rng_state(checkpoint['rng'])
        if device.type == 'cuda' and checkpoint['cuda_rng'] is not None:
            torch.cuda.set_rng_state(checkpoint['cuda_rng'], device)
    args.output.mkdir(parents=True, exist_ok=True)
    settings = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    (args.output / 'settings.json').write_text(json.dumps(settings, indent=2) + '\n')
    stream = batches(dataset, args, epoch, offset)
    print(f'Training images: {len(dataset)}; trainable parameters: {sum(p.numel() for p in parameters)}', flush=True)
    for step in range(start + 1, args.steps + 1):
        optimizer.zero_grad(set_to_none=True)
        metrics = torch.zeros(3, device=device)
        for _ in range(args.accumulation):
            (clean, prompts), epoch, offset = next(stream)
            clean = clean.to(device)
            reference = degrade(clean)
            if torch.rand(1).item() < 0.15:
                prompts = [''] * len(prompts)
            condition = encoder(list(prompts))
            loss, fm, freq = training_loss(model, frequency, clean, reference, condition,
                                            unconditional.expand(len(clean), -1, -1))
            if not torch.isfinite(loss):
                raise RuntimeError(f'Non-finite loss at step {step}')
            (loss / args.accumulation).backward()
            metrics += torch.stack([loss.detach(), fm, freq]) / args.accumulation
        norm = torch.nn.utils.clip_grad_norm_(parameters, 1.0, error_if_nonfinite=True)
        optimizer.step()
        if step == start + 1 or step % 50 == 0 or step == args.steps:
            loss_value, fm_value, freq_value = metrics.tolist()
            print(f'step {step}/{args.steps} loss={loss_value:.6f} fm={fm_value:.6f} freq={freq_value:.6f} grad={norm.item():.4f}', flush=True)
        if step % args.save_every == 0 or step == args.steps:
            save_checkpoint(args.output / 'last.pt', model, optimizer, step, epoch, offset, args)
            # This smaller file is all infer.py needs, in addition to the base.
            torch.save({'state_dict': adapter_state(model), 'step': step}, args.output / f'rsdr_step{step}.pt')
    print(f'Saved adapter and resumable checkpoint to {args.output}', flush=True)


if __name__ == '__main__':
    main()
