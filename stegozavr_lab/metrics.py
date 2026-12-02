import cv2
import numpy as np


def psnr(original: np.ndarray, modified: np.ndarray) -> float:
    a = original.astype(np.float32); b = modified.astype(np.float32)
    mse = float(np.mean((a - b) ** 2))
    return float("inf") if mse == 0 else 10 * np.log10((255.0 ** 2) / mse)


def ssim_global(original: np.ndarray, modified: np.ndarray) -> float:
    """Global SSIM approximation; not a replacement for windowed SSIM in final studies."""
    x = cv2.cvtColor(original, cv2.COLOR_BGR2GRAY).astype(np.float64)
    y = cv2.cvtColor(modified, cv2.COLOR_BGR2GRAY).astype(np.float64)
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    mx, my = x.mean(), y.mean()
    vx, vy = x.var(), y.var()
    cov = ((x - mx) * (y - my)).mean()
    return float(((2*mx*my+c1)*(2*cov+c2))/((mx*mx+my*my+c1)*(vx+vy+c2)))


def bit_error_rate(a: list[int], b: list[int]) -> float:
    n = min(len(a), len(b))
    return float("nan") if n == 0 else sum(x != y for x, y in zip(a[:n], b[:n])) / n


def phash(image: np.ndarray) -> int:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    small = cv2.resize(gray, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
    dct = cv2.dct(small)[:8, :8]
    vals = dct.flatten()[1:]
    med = np.median(vals)
    bits = (dct.flatten() > med).astype(np.uint8)
    value = 0
    for bit in bits: value = (value << 1) | int(bit)
    return value


def phash_distance(a: np.ndarray, b: np.ndarray) -> int:
    return (phash(a) ^ phash(b)).bit_count()
