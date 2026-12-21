import torch

from kernel_estimation.kernel_ops import crop_kernel, postprocess_kernel

FFT_ESTIMATION_METHOD = "gradient_domain_periodic_forward_difference_v1"


def estimate_kernel_fft(hq, lq, size, gamma):
    """Fit a shared RGB kernel to the horizontal and vertical image gradients."""
    if hq.ndim != 3 or hq.shape[0] != 3:
        raise ValueError("HQ must have shape (3, H, W).")
    if hq.shape != lq.shape:
        raise ValueError("HQ and LQ must have the same shape.")
    if gamma < 0:
        raise ValueError("Gamma must be nonnegative.")

    hq_fft = torch.fft.fft2(hq, dim=(-2, -1), norm="backward")
    lq_fft = torch.fft.fft2(lq, dim=(-2, -1), norm="backward")

    height, width = hq.shape[-2:]
    fy = torch.fft.fftfreq(height, device=hq.device, dtype=hq.dtype)
    fx = torch.fft.fftfreq(width, device=hq.device, dtype=hq.dtype)
    # A periodic forward difference has squared Fourier magnitude 4 sin²(π f).
    gradient_power = 4 * (
        torch.sin(torch.pi * fy[:, None]).square() + torch.sin(torch.pi * fx[None, :]).square()
    )
    numerator = gradient_power * (hq_fft.conj() * lq_fft).sum(dim=0)
    denominator = gradient_power * hq_fft.abs().square().sum(dim=0) + gamma
    # The gradients contain no DC information. Use the zero-DC solution also at gamma=0.
    denominator[0, 0] = 1
    if torch.any(denominator == 0):
        raise ValueError("FFT denominator is zero. The kernel cannot be uniquely estimated.")

    kernel_fft = numerator / denominator

    kernel = torch.fft.ifft2(kernel_fft, dim=(-2, -1), norm="backward").real
    kernel = torch.fft.fftshift(kernel, dim=(-2, -1))

    kernel_raw = crop_kernel(kernel, size)
    kernel_final = postprocess_kernel(kernel_raw)
    return kernel_raw, kernel_final
