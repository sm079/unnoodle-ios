"""Weight quantizers matching ccv's on-device formats."""
import math

import torch

BLOCK = 16_384  # weights per q8p codebook


def hadamard(size, device):
    h4 = torch.tensor([[1, 1, 1, -1], [1, 1, -1, 1], [1, -1, 1, 1], [-1, 1, 1, 1]],
                      dtype=torch.float64, device=device)
    h = h4
    while h.shape[0] < size:
        h = torch.kron(h, h4)
    return (h / math.sqrt(size)).float()



def quantize_8i_rowwise(w, iterations=8):
    """int8 rows and fp16 row scales as ccv_nnc_quantize_8i_rowwise (fp16 scales):
    start from max|row| / 127, refit the scale by least squares up to 8 times, keep
    the scale with the smallest squared error, round to nearest, clamp to ±127."""
    w = w.double()
    scale = (w.abs().amax(dim=1) / 127).to(torch.float16).double()
    best = scale.clone()
    best_sse = torch.full_like(scale, float("inf"))
    for _ in range(iterations):
        safe = torch.where(scale > 0, scale, torch.ones_like(scale))
        q = torch.clamp(torch.round(w / safe[:, None]), -127, 127)
        sse = ((w - q * scale[:, None]) ** 2).sum(dim=1)
        better = (sse < best_sse) & (scale > 0)
        best = torch.where(better, scale, best)
        best_sse = torch.where(better, sse, best_sse)
        num = (q * w).sum(dim=1)
        den = (q * q).sum(dim=1)
        scale = torch.where((den > 0) & (num > 0), num / den.clamp(min=1e-30), scale)
        scale = scale.to(torch.float16).double()
    safe = torch.where(best > 0, best, torch.ones_like(best))
    q = torch.clamp(torch.round(w / safe[:, None]), -127, 127).to(torch.int8)
    q[best <= 0] = 0
    return q, best.to(torch.float16)



@torch.no_grad()
def kmeans_q8p(values, iterations=20, batch=2048):
    """values: 1-D fp16 tensor on the GPU. Returns the q8p payload (bytes) and the
    decoded tensor for error checks."""
    n = values.numel()
    blocks = (n + BLOCK - 1) // BLOCK
    parts = []
    decoded = torch.empty(n, dtype=torch.float16, device=values.device)
    full = n // BLOCK

    def encode(x):  # x: [B, L] fp32
        b, length = x.shape
        # Seed half the codebook at quantiles and half evenly over the range: quantiles
        # alone leave the tails with no entries, which Lloyd steps barely repair.
        sorted_x, _ = torch.sort(x, dim=1)
        q = ((torch.arange(128, device=x.device) + 0.5) / 128 * length).long().clamp_(max=length - 1)
        lo, hi = sorted_x[:, :1], sorted_x[:, -1:]
        even = lo + (hi - lo) * (torch.arange(128, device=x.device) + 0.5) / 128
        c, _ = torch.sort(torch.cat((sorted_x[:, q], even), 1), dim=1)
        for _ in range(iterations):
            mid = (c[:, 1:] + c[:, :-1]) * 0.5
            a = torch.searchsorted(mid.contiguous(), x.contiguous())
            sums = torch.zeros(b, 256, device=x.device).scatter_add_(1, a, x)
            counts = torch.zeros(b, 256, device=x.device).scatter_add_(1, a, torch.ones_like(x))
            c = torch.where(counts > 0, sums / counts.clamp(min=1), c)
            c, _ = torch.sort(c, dim=1)
        c16 = c.half()
        mid = (c16.float()[:, 1:] + c16.float()[:, :-1]) * 0.5
        a = torch.searchsorted(mid.contiguous(), x.contiguous())
        return c16, a.to(torch.uint8), torch.gather(c16, 1, a)

    flat = values.float()
    for start in range(0, full, batch):
        stop = min(full, start + batch)
        x = flat[start * BLOCK:stop * BLOCK].view(stop - start, BLOCK)
        c16, idx, dec = encode(x)
        decoded[start * BLOCK:stop * BLOCK] = dec.reshape(-1)
        cb = c16.cpu().numpy().view("uint8").reshape(stop - start, 512)
        ib = idx.cpu().numpy()
        for row in range(stop - start):
            parts.append(cb[row].tobytes())
            parts.append(ib[row].tobytes())
    if full < blocks:
        x = flat[full * BLOCK:].view(1, -1)
        c16, idx, dec = encode(x)
        decoded[full * BLOCK:] = dec.reshape(-1)
        parts.append(c16.cpu().numpy().view("uint8").tobytes())
        parts.append(idx.cpu().numpy().tobytes())
    payload = b"".join(parts)
    assert len(payload) == n + blocks * 256 * 2, (len(payload), n, blocks)
    return payload, decoded

