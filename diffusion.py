"""RSDR flow-matching loss and second-order AdamLM sampling, adapted from DeCo."""
import torch
import torch.nn as nn
import torch.nn.functional as F
from model import autocast

class FrequencyLoss(nn.Module):

    def __init__(self):
        super().__init__()
        self.block_size = 8
        self.register_buffer('dct_mat', self._create_dct_matrix(8))
        self.register_buffer('freq_w', self._build_freq_weight())

    def forward(self, prediction, target):
        difference = self._dct(self._rgb2ycbcr(prediction)) - self._dct(self._rgb2ycbcr(target))
        return (self.freq_w * difference.square()).mean()

    def _create_dct_matrix(self, N: int):
        import math
        n = torch.arange(N, dtype=torch.float32)
        k = torch.arange(N, dtype=torch.float32).unsqueeze(1)
        C = torch.cos(math.pi * (2 * n + 1) * k / (2.0 * N))
        alpha = torch.sqrt(torch.tensor(2.0) / N) * torch.ones(N)
        alpha[0] = math.sqrt(1.0 / N)
        C = alpha.unsqueeze(1) * C
        return C

    def _rgb2ycbcr(self, x: torch.Tensor):
        """RGB -> YCbCr, x in [B,C,H,W]"""
        r = x[:, 0:1, :, :]
        g = x[:, 1:2, :, :]
        b = x[:, 2:3, :, :]
        y = 0.299 * r + 0.587 * g + 0.114 * b
        cb = -0.168736 * r - 0.331264 * g + 0.5 * b
        cr = 0.5 * r - 0.418688 * g - 0.081312 * b
        return torch.cat([y, cb, cr], dim=1)

    def _dct(self, x: torch.Tensor):
        """
        8x8 block DCT, 返回 (B,C,Bh,Bw,bs,bs)
        """
        bs = self.block_size
        B, C, H, W = x.shape
        pad_h = -H % bs
        pad_w = -W % bs
        if pad_h > 0 or pad_w > 0:
            x = F.pad(x, (0, pad_w, 0, pad_h), mode='reflect')
        B, C, H2, W2 = x.shape
        Bh, Bw = (H2 // bs, W2 // bs)
        blocks = x.unfold(2, bs, bs).unfold(3, bs, bs)
        blocks = blocks.contiguous().view(-1, bs, bs)
        Cmat = self.dct_mat.to(x.device, x.dtype)
        dct_flat = torch.matmul(Cmat.unsqueeze(0), blocks)
        dct_flat = torch.matmul(dct_flat, Cmat.t().unsqueeze(0))
        return dct_flat.view(B, C, Bh, Bw, bs, bs)

    def _build_freq_weight(self, quality=85, mode='inv_gamma', gamma=1.0):
        lum_q = torch.tensor([[16, 11, 10, 16, 24, 40, 51, 61], [12, 12, 14, 19, 26, 58, 60, 55], [14, 13, 16, 24, 40, 57, 69, 56], [14, 17, 22, 29, 51, 87, 80, 62], [18, 22, 37, 56, 68, 109, 103, 77], [24, 35, 55, 64, 81, 104, 113, 92], [49, 64, 78, 87, 103, 121, 120, 101], [72, 92, 95, 98, 112, 100, 103, 99]], dtype=torch.float32)
        chr_q = torch.tensor([[17, 18, 24, 47, 99, 99, 99, 99], [18, 21, 26, 66, 99, 99, 99, 99], [24, 26, 56, 99, 99, 99, 99, 99], [47, 66, 99, 99, 99, 99, 99, 99], [99, 99, 99, 99, 99, 99, 99, 99], [99, 99, 99, 99, 99, 99, 99, 99], [99, 99, 99, 99, 99, 99, 99, 99], [99, 99, 99, 99, 99, 99, 99, 99]], dtype=torch.float32)

        def scale_q(base_q, quality):
            q = max(1, min(100, int(quality)))
            if q < 50:
                scale = 5000 / q
            else:
                scale = 200 - 2 * q
            return torch.floor((base_q * scale + 50) / 100).clamp(1, 255)
        Q_y = scale_q(lum_q, quality)
        Q_cbcr = scale_q(chr_q, quality)

        def q_to_weight(Q):
            if mode == 'inv':
                w = 1.0 / Q
            elif mode == 'inv_gamma':
                w = (Q.mean() / Q) ** gamma
            else:
                raise ValueError("mode must be 'inv' or 'inv_gamma'")
            return w / w.mean()
        w_y = q_to_weight(Q_y)
        w_cb = q_to_weight(Q_cbcr)
        w_cr = q_to_weight(Q_cbcr)
        w = torch.stack([w_y, w_cb, w_cr], dim=0)
        return w.unsqueeze(0).unsqueeze(2).unsqueeze(3)


def degrade(clean):
    reference = clean.clone()
    if torch.rand(1).item() < 0.3:
        level = torch.rand(len(clean), 1, 1, 1, device=clean.device) * 0.15 + 0.02
        reference = reference + torch.randn_like(reference) * level
    if torch.rand(1).item() < 0.3:
        from torchvision.transforms.functional import gaussian_blur
        size = int(torch.randint(3, 7, (1,)).item() * 2 + 1)
        sigma = torch.rand(1).item() * 1.5 + 0.5
        reference = gaussian_blur(reference, [size, size], [sigma, sigma])
    return reference.clamp(-1, 1)


def training_loss(model, frequency, clean, reference, condition, uncondition):
    # Match the original 10% per-image unconditional conditioning dropout.
    mask = (torch.rand(len(clean), device=clean.device) < 0.1).view(-1, 1, 1).to(condition.dtype)
    condition = condition * (1 - mask) + uncondition * mask
    t = torch.randn(len(clean), device=clean.device).sigmoid()
    t = t / (t + (1 - t) * 4.0)
    noise = torch.randn_like(clean)
    noisy = t[:, None, None, None] * clean + (1 - t[:, None, None, None]) * noise
    target = clean - noise
    with autocast(clean.device):
        prediction = model(noisy, t, condition, x_ref=reference)
        fm = (prediction - target).square().mean()
        freq = frequency(prediction, target)
        loss = fm + freq
    return loss, fm.detach(), freq.detach()


@torch.no_grad()
def sample(model, reference, noise, condition, uncondition, steps=25, guidance=4.0):
    """Original second-order AdamLM update with time shift 3.0 and CFG."""
    if steps < 1:
        raise ValueError('Sampling steps must be positive')
    times = torch.cat([torch.linspace(0, 1 - 1 / steps, steps), torch.tensor([1.0])])
    times = times / (times + (1 - times) * 3.0)
    x = noise
    time = torch.zeros(len(x), device=x.device, dtype=x.dtype)
    previous = None
    text = torch.cat([uncondition, condition])
    fixed_reference = torch.cat([reference, reference])
    with autocast(x.device):
        for i in range(steps):
            prediction = model(torch.cat([x, x]), time.repeat(2), text, x_ref=fixed_reference)
            negative, positive = prediction.chunk(2)
            scale = guidance if 0 < time[0] < 1 else 1.0
            current = negative + scale * (positive - negative)
            if previous is None:
                velocity = current
            else:
                t1, t2 = times[i - 1], times[i]
                start, end = times[i], times[i + 1]
                a = 0.5 / (t1 - t2) * ((end - t2) ** 2 - (start - t2) ** 2)
                b = 0.5 / (t2 - t1) * ((end - t1) ** 2 - (start - t1) ** 2)
                velocity = torch.zeros_like(current)
                velocity += (a / (a + b)) * previous
                velocity += (b / (a + b)) * current
            dt = times[i + 1] - times[i]
            x = x + velocity * dt
            time += dt
            previous = current
    return x
