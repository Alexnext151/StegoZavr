from pathlib import Path
import time
import cv2
from .coding import make_packet, parse_packet
from .embedding import embed, extract
from .channel import apply_channel
from .metrics import psnr, ssim_global, phash_distance


class Experiment:
    def __init__(self):
        self.original = None
        self.stego = None
        self.transmitted = None
        self.method = "LSB"
        self.use_fec = False
        self.bit_count = 0
        self.strength = 18.0
        self.last_stats = {}

    def load(self, path: str):
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None: raise ValueError("Не удалось открыть изображение")
        self.original = image
        self.stego = self.transmitted = None
        return image.shape[1], image.shape[0]

    def embed_message(self, message: str, method: str, use_fec: bool, strength: float = 18.0):
        if self.original is None: raise ValueError("Сначала загрузите изображение")
        bits = make_packet(message, use_fec)
        started = time.perf_counter()
        result = embed(self.original, bits, method, strength)
        elapsed = (time.perf_counter() - started) * 1000
        self.stego = result; self.transmitted = result.copy()
        self.method, self.use_fec, self.bit_count, self.strength = method, use_fec, len(bits), strength
        self.last_stats = {"payload_bits": len(bits), "embedding_ms": elapsed,
                           "PSNR, dB": psnr(self.original, result),
                           "SSIM (global)": ssim_global(self.original, result)}
        return result, self.last_stats

    def channel(self, mode: str, amount: float, seed: int = 42):
        if self.stego is None: raise ValueError("Сначала встроите сообщение")
        self.transmitted = apply_channel(self.stego, mode, amount, seed)
        self.last_stats.update({"Канал": mode, "Параметр канала": amount,
                                "pHash distance": phash_distance(self.original, self.transmitted)})
        return self.transmitted

    def extract_message(self):
        if self.transmitted is None: raise ValueError("Нет изображения для извлечения")
        started = time.perf_counter()
        bits = extract(self.transmitted, self.bit_count, self.method, self.strength)
        message, stats = parse_packet(bits, self.use_fec)
        stats["extraction_ms"] = (time.perf_counter() - started) * 1000
        self.last_stats.update(stats)
        return message, stats

    @staticmethod
    def save(image, path: str):
        if not cv2.imwrite(str(path), image): raise OSError(f"Не удалось сохранить файл: {path}")
