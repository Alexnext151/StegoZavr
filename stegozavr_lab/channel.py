"""Transmission channel models used in reproducible experiments."""
import cv2
import numpy as np


def _canonical_mode(mode: str) -> str:
    """Normalize UI/report labels without case-sensitive alias failures."""
    key = " ".join(str(mode).strip().casefold().replace("_", " ").replace("-", " ").split())
    aliases = {
        "без искажений": "none",
        "none": "none",
        "no distortion": "none",
        "гауссов шум": "gaussian",
        "gaussian noise": "gaussian",
        "импульсный шум": "impulse",
        "impulse noise": "impulse",
        "jpeg сжатие": "jpeg",
        "jpeg compression": "jpeg",
        "jpeg": "jpeg",
        "размытие": "blur",
        "blur": "blur",
        "изменение яркости": "brightness",
        "brightness change": "brightness",
        "ошибки lsb": "lsb_errors",
        "lsb errors": "lsb_errors",
        "ошибки младших битов": "lsb_errors",
    }
    if key not in aliases:
        raise ValueError(f"Неизвестная модель канала: {mode}")
    return aliases[key]


def apply_channel(image: np.ndarray, mode: str, amount: float = 10.0, seed: int = 42) -> np.ndarray:
    if image is None or image.ndim not in (2, 3):
        raise ValueError("Ожидается корректное изображение в виде массива NumPy")
    rng = np.random.default_rng(seed)
    mode = _canonical_mode(mode)
    if mode == "none":
        return image.copy()
    if mode == "gaussian":
        noise = rng.normal(0, float(amount), image.shape)
        return np.clip(image.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    if mode == "impulse":
        out = image.copy()
        mask = rng.random(image.shape[:2]) < min(max(float(amount) / 100, 0), 1)
        salt = rng.random(image.shape[:2]) < 0.5
        out[mask & salt] = 255
        out[mask & ~salt] = 0
        return out
    if mode == "jpeg":
        quality = int(np.clip(float(amount), 1, 100))
        ok, enc = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, quality])
        if not ok:
            raise RuntimeError("Не удалось выполнить JPEG-кодирование")
        decoded = cv2.imdecode(enc, cv2.IMREAD_UNCHANGED)
        if decoded is None:
            raise RuntimeError("Не удалось выполнить JPEG-декодирование")
        return decoded
    if mode == "blur":
        k = max(3, int(amount) | 1)
        return cv2.GaussianBlur(image, (k, k), 0)
    if mode == "brightness":
        return np.clip(image.astype(np.int16) + int(amount), 0, 255).astype(np.uint8)
    if mode == "lsb_errors":
        if image.ndim != 3 or image.shape[2] < 1:
            raise ValueError("Модель ошибок LSB требует цветное изображение")
        out = image.copy()
        flat = out.reshape(-1, out.shape[2])
        fraction = min(max(float(amount) / 100, 0), 1)
        n = int(len(flat) * fraction)
        if n:
            indices = rng.choice(len(flat), n, replace=False)
            flat[indices, 0] ^= 1
        return out
    raise AssertionError("Недостижимая ветвь модели канала")
