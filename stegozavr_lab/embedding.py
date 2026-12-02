"""LSB, block-DCT and Haar-DWT watermarking methods."""
import cv2
import numpy as np


def _capacity_check(image: np.ndarray, nbits: int, factor: int = 1):
    capacity = image.shape[0] * image.shape[1]
    if nbits * factor > capacity:
        raise ValueError(f"Недостаточная ёмкость: нужно {nbits*factor} блоков/пикселей, доступно {capacity}")


def lsb_embed(image: np.ndarray, bits: list[int]) -> np.ndarray:
    if image.ndim != 3 or image.shape[2] < 3:
        raise ValueError("Для LSB требуется цветное изображение")
    _capacity_check(image, len(bits))
    out = image.copy()
    flat = out.reshape(-1, out.shape[2])
    # Один бит на пиксель: младший бит синего канала (BGR index 0).
    for i, bit in enumerate(bits):
        flat[i, 0] = (int(flat[i, 0]) & 0xFE) | int(bit)
    return out


def lsb_extract(image: np.ndarray, nbits: int) -> list[int]:
    if nbits > image.shape[0] * image.shape[1]:
        raise ValueError("Запрошенная длина превышает ёмкость изображения")
    flat = image.reshape(-1, image.shape[2])
    return [int(flat[i, 0]) & 1 for i in range(nbits)]


def dct_embed(image: np.ndarray, bits: list[int], strength: float = 18.0) -> np.ndarray:
    """Simple non-blind QIM-like embedding in luminance 8x8 DCT blocks."""
    ycc = cv2.cvtColor(image, cv2.COLOR_BGR2YCrCb)
    y = ycc[:, :, 0].astype(np.float32)
    h, w = y.shape
    blocks = (h // 8) * (w // 8)
    _capacity_check(y, len(bits), 1)
    if len(bits) > blocks:
        raise ValueError(f"Для DCT нужно {len(bits)} блоков 8x8, доступно {blocks}")
    idx = 0
    for by in range(0, h - 7, 8):
        for bx in range(0, w - 7, 8):
            if idx >= len(bits): break
            block = cv2.dct(y[by:by+8, bx:bx+8])
            # Коэффициент (2,3): принудительно в чётный/нечётный квантованный интервал.
            c = block[2, 3]
            q = max(2.0, strength)
            bit = int(bits[idx])
            # Two interleaved quantization lattices: 0 -> 2kq, 1 -> (2k+1)q.
            k = np.round((c - bit * q) / (2.0 * q))
            block[2, 3] = k * 2.0 * q + bit * q
            y[by:by+8, bx:bx+8] = cv2.idct(block)
            idx += 1
        if idx >= len(bits): break
    ycc[:, :, 0] = np.clip(y, 0, 255).astype(np.uint8)
    return cv2.cvtColor(ycc, cv2.COLOR_YCrCb2BGR)


def dct_extract(image: np.ndarray, nbits: int, strength: float = 18.0) -> list[int]:
    y = cv2.cvtColor(image, cv2.COLOR_BGR2YCrCb)[:, :, 0].astype(np.float32)
    h, w = y.shape
    if nbits > (h // 8) * (w // 8):
        raise ValueError("Недостаточно DCT-блоков для извлечения")
    bits = []
    q = max(2.0, strength)
    for by in range(0, h - 7, 8):
        for bx in range(0, w - 7, 8):
            block = cv2.dct(y[by:by+8, bx:bx+8])
            c = float(block[2, 3])
            nearest0 = np.round(c / (2.0 * q)) * 2.0 * q
            nearest1 = np.round((c - q) / (2.0 * q)) * 2.0 * q + q
            bits.append(int(abs(c - nearest1) < abs(c - nearest0)))
            if len(bits) == nbits: return bits
    return bits


def dwt_embed(image: np.ndarray, bits: list[int], strength: float = 12.0) -> np.ndarray:
    try:
        import pywt
    except ImportError as exc:
        raise RuntimeError("Для DWT установите PyWavelets: pip install PyWavelets") from exc
    ycc = cv2.cvtColor(image, cv2.COLOR_BGR2YCrCb)
    y = ycc[:, :, 0].astype(np.float32)
    cA, (cH, cV, cD) = pywt.dwt2(y, "haar")
    flat = cH.reshape(-1)
    if len(bits) > len(flat): raise ValueError("Недостаточно DWT-коэффициентов")
    q = max(2.0, strength)
    for i, bit in enumerate(bits):
        k = np.round((flat[i] - int(bit) * q) / (2.0 * q))
        flat[i] = k * 2.0 * q + int(bit) * q
    rec = pywt.idwt2((cA, (cH, cV, cD)), "haar")
    ycc[:, :, 0] = np.clip(rec[:y.shape[0], :y.shape[1]], 0, 255).astype(np.uint8)
    return cv2.cvtColor(ycc, cv2.COLOR_YCrCb2BGR)


def dwt_extract(image: np.ndarray, nbits: int, strength: float = 12.0) -> list[int]:
    import pywt
    y = cv2.cvtColor(image, cv2.COLOR_BGR2YCrCb)[:, :, 0].astype(np.float32)
    _, (cH, _, _) = pywt.dwt2(y, "haar")
    if nbits > cH.size: raise ValueError("Недостаточно DWT-коэффициентов")
    q = max(2.0, strength)
    result = []
    for value in cH.reshape(-1)[:nbits]:
        nearest0 = np.round(value / (2.0 * q)) * 2.0 * q
        nearest1 = np.round((value - q) / (2.0 * q)) * 2.0 * q + q
        result.append(int(abs(value - nearest1) < abs(value - nearest0)))
    return result


def embed(image: np.ndarray, bits: list[int], method: str, strength: float = 18.0) -> np.ndarray:
    method = method.upper()
    if method == "LSB": return lsb_embed(image, bits)
    if method == "DCT": return dct_embed(image, bits, strength)
    if method == "DWT": return dwt_embed(image, bits, strength)
    raise ValueError(f"Неизвестный метод: {method}")


def extract(image: np.ndarray, nbits: int, method: str, strength: float = 18.0) -> list[int]:
    method = method.upper()
    if method == "LSB": return lsb_extract(image, nbits)
    if method == "DCT": return dct_extract(image, nbits, strength)
    if method == "DWT": return dwt_extract(image, nbits, strength)
    raise ValueError(f"Неизвестный метод: {method}")
