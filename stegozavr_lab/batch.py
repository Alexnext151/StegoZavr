"""Reproducible, optionally parallel batch experiments over image folders.

Parallelism is by source image. Each process owns its image buffers and returns
plain report records; only the parent process writes the report file.
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
import hashlib
import multiprocessing
import os
import time
from collections import Counter, defaultdict

import cv2

from .coding import make_packet, parse_packet
from .embedding import embed, extract
from .channel import apply_channel
from .metrics import psnr, ssim_global, phash, bit_error_rate

SUPPORTED_EXTENSIONS = {".png", ".bmp", ".jpg", ".jpeg", ".tif", ".tiff", ".pgm"}


@dataclass(frozen=True)
class ChannelCase:
    name: str
    amount: float


DEFAULT_METHODS = ("LSB", "DCT", "DWT")
DEFAULT_FEC_OPTIONS = (False, True)
DEFAULT_CHANNELS = (
    ChannelCase("без искажений", 0),
    ChannelCase("гауссов шум", 5),
    ChannelCase("гауссов шум", 15),
    ChannelCase("импульсный шум", 0.5),
    ChannelCase("импульсный шум", 2),
    ChannelCase("JPEG-сжатие", 90),
    ChannelCase("JPEG-сжатие", 70),
    ChannelCase("JPEG-сжатие", 50),
    ChannelCase("размытие", 3),
    ChannelCase("изменение яркости", 20),
    ChannelCase("изменение яркости", -20),
    ChannelCase("ошибки LSB", 0.1),
    ChannelCase("ошибки LSB", 1.0),
)


def recommended_worker_count() -> int:
    """Conservative default for Ryzen 7 3700X (8C/16T)."""
    return max(1, min(8, os.cpu_count() or 1))


def discover_images(folder: str | Path, recursive: bool = True) -> list[Path]:
    root = Path(folder)
    if not root.is_dir():
        raise NotADirectoryError(f"Папка не найдена: {root}")
    iterator = root.rglob("*") if recursive else root.glob("*")
    return sorted(p for p in iterator if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _fmt(value) -> str:
    if isinstance(value, float):
        if value == float("inf"):
            return "inf"
        if value != value:
            return "n/a"
        return f"{value:.6f}"
    return str(value)


def _run_one_image(args: tuple) -> dict:
    """Top-level picklable worker. Runs the full matrix for one source image."""
    image_index, path_text, message, strength, seed, methods, fec_options, channels = args
    # Prevent each worker from creating its own OpenCV thread pool. This avoids
    # oversubscription when several image processes run concurrently.
    cv2.setNumThreads(1)
    path = Path(path_text)
    records: list[str] = []
    successes = failures = 0
    tests_per_image = len(methods) * len(fec_options) * len(channels)
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    records.extend(["#" * 72, f"ИЗОБРАЖЕНИЕ {image_index}: {path.name}", f"Путь: {path}"])

    if image is None:
        records.append("ОШИБКА: OpenCV не смог прочитать изображение.")
        for method in methods:
            for use_fec in fec_options:
                for case in channels:
                    records.append(
                        f"метод={method} | FEC={'Hamming(8,4)' if use_fec else 'нет'} | "
                        f"канал={case.name} | параметр={case.amount} | статус=ОШИБКА ЧТЕНИЯ ИЗОБРАЖЕНИЯ"
                    )
                    failures += 1
        return {"index": image_index, "records": records, "successes": 0,
                "failures": failures, "tests": tests_per_image}

    h, w = image.shape[:2]
    try:
        file_hash = sha256_file(path)
    except OSError:
        file_hash = "не удалось вычислить"
    records.extend([f"Размер: {w}x{h}; SHA-256: {file_hash}", "-" * 72])

    # Cache source-image metrics once per image.
    source_phash = phash(image)

    for method in methods:
        for use_fec in fec_options:
            packet_bits = make_packet(message, use_fec)
            packet_label = "Hamming(8,4)" if use_fec else "нет"
            # The embedded image and its quality metrics do not depend on the
            # channel case. Compute them once, then reuse for all channels.
            try:
                embed_start = time.perf_counter()
                watermarked = embed(image, packet_bits, method, strength)
                embed_ms = (time.perf_counter() - embed_start) * 1000
                stego_psnr = psnr(image, watermarked)
                stego_ssim = ssim_global(image, watermarked)
            except Exception as exc:
                for case in channels:
                    records.append(
                        f"метод={method} | FEC={packet_label} | канал={case.name} | "
                        f"параметр={case.amount} | статус=ОШИБКА ВСТРАИВАНИЯ | "
                        f"причина={type(exc).__name__}: {exc}"
                    )
                    failures += 1
                continue

            for case in channels:
                case_start = time.perf_counter()
                fields = {"метод": method, "FEC": packet_label,
                          "канал": case.name, "параметр": case.amount}
                try:
                    received = apply_channel(watermarked, case.name, case.amount, seed)
                    extract_start = time.perf_counter()
                    received_bits = extract(received, len(packet_bits), method, strength)
                    extract_ms = (time.perf_counter() - extract_start) * 1000
                    ber = bit_error_rate(packet_bits, received_bits)
                    extracted_message = ""
                    packet_stats = {}
                    parse_error = None
                    try:
                        extracted_message, packet_stats = parse_packet(received_bits, use_fec)
                    except Exception as exc:
                        parse_error = str(exc)
                    result_ok = parse_error is None and extracted_message == message
                    successes += int(result_ok)
                    failures += int(not result_ok)
                    values = {
                        **fields,
                        "статус": "УСПЕХ" if result_ok else "ОШИБКА ПРОВЕРКИ",
                        "BER": _fmt(ber),
                        "PSNR_stego_dB": _fmt(stego_psnr),
                        "SSIM_stego_global": _fmt(stego_ssim),
                        "PSNR_received_dB": _fmt(psnr(image, received)),
                        "SSIM_received_global": _fmt(ssim_global(image, received)),
                        "pHash_distance": (source_phash ^ phash(received)).bit_count(),
                        "встраивание_ms": _fmt(embed_ms),
                        "извлечение_ms": _fmt(extract_ms),
                        "исправлено_слов": packet_stats.get("corrected_codewords", 0),
                        "двойных_ошибок_обнаружено": packet_stats.get("detected_double_errors", 0),
                        "CRC32": packet_stats.get("crc_ok", False),
                        "длительность_испытания_ms": _fmt((time.perf_counter() - case_start) * 1000),
                    }
                    records.append(" | ".join(f"{key}={value}" for key, value in values.items()))
                    if parse_error:
                        records.append(f"    Причина: {parse_error}")
                except Exception as exc:
                    failures += 1
                    records.append(" | ".join(f"{key}={value}" for key, value in fields.items()) +
                                   f" | статус=ИСКЛЮЧЕНИЕ | причина={type(exc).__name__}: {exc}")
    records.append("")
    return {"index": image_index, "records": records, "successes": successes,
            "failures": failures, "tests": tests_per_image}


def run_batch(
    input_folder: str | Path,
    report_path: str | Path,
    message: str,
    strength: float = 18.0,
    seed: int = 42,
    progress_callback=None,
    methods=DEFAULT_METHODS,
    fec_options=DEFAULT_FEC_OPTIONS,
    channels=DEFAULT_CHANNELS,
    max_workers: int = 1,
) -> dict:
    """Run the full matrix; max_workers=1 is sequential, >1 uses processes."""
    files = discover_images(input_folder)
    if not files:
        raise ValueError("В выбранной папке не найдены поддерживаемые изображения")
    if not message:
        raise ValueError("Сообщение ЦВЗ не должно быть пустым")
    max_workers = max(1, min(int(max_workers), len(files), os.cpu_count() or 1))
    total = len(files) * len(methods) * len(fec_options) * len(channels)
    tests_per_image = len(methods) * len(fec_options) * len(channels)
    started_all = time.perf_counter()
    args = [
        (i, str(path), message, strength, seed, tuple(methods), tuple(fec_options), tuple(channels))
        for i, path in enumerate(files, start=1)
    ]
    results: dict[int, dict] = {}
    done_tests = 0

    if max_workers == 1:
        cv2.setNumThreads(1)
        for item in args:
            result = _run_one_image(item)
            results[result["index"]] = result
            done_tests += result["tests"]
            if progress_callback:
                progress_callback(done_tests, total, f"{Path(item[1]).name}: обработано")
    else:
        # Windows uses spawn; _run_one_image is module-level and all arguments
        # are picklable dataclasses/tuples/paths converted to strings.
        with ProcessPoolExecutor(max_workers=max_workers, mp_context=multiprocessing.get_context("spawn")) as pool:
            futures = {pool.submit(_run_one_image, item): item for item in args}
            for future in as_completed(futures):
                item = futures[future]
                try:
                    result = future.result()
                except Exception as exc:
                    result = {
                        "index": item[0],
                        "records": ["#" * 72, f"ИЗОБРАЖЕНИЕ {item[0]}: {Path(item[1]).name}",
                                    f"ОШИБКА РАБОЧЕГО ПРОЦЕССА: {type(exc).__name__}: {exc}"],
                        "successes": 0, "failures": tests_per_image, "tests": tests_per_image,
                    }
                results[result["index"]] = result
                done_tests += result["tests"]
                if progress_callback:
                    progress_callback(done_tests, total, f"{Path(item[1]).name}: обработано ({max_workers} процессов)")

    successes = sum(r["successes"] for r in results.values())
    failures = sum(r["failures"] for r in results.values())
    elapsed = time.perf_counter() - started_all
    # Build diagnostic aggregates from per-test records. Exceptions are kept
    # separate from executed extraction failures so denominators stay explicit.
    by_method = Counter()
    by_channel = Counter()
    by_fec = Counter()
    status_counts = Counter()
    for result in results.values():
        for record in result["records"]:
            if not record.startswith("метод="):
                continue
            parts = {}
            for fragment in record.split(" | "):
                if "=" in fragment:
                    key, value = fragment.split("=", 1)
                    parts[key] = value
            if "метод" not in parts or "статус" not in parts:
                continue
            status = parts["статус"]
            status_counts[status] += 1
            by_method[(parts["метод"], status)] += 1
            by_channel[(parts.get("канал", "?"), status)] += 1
            by_fec[(parts.get("FEC", "?"), status)] += 1
    executed = sum(v for k, v in status_counts.items()
                   if k == "УСПЕХ" or k == "ОШИБКА ПРОВЕРКИ")
    exceptions = sum(v for k, v in status_counts.items()
                     if k not in ("УСПЕХ", "ОШИБКА ПРОВЕРКИ"))
    lines = [
        "STEGOZAVR EXPERIMENT — ОТЧЁТ ПАКЕТНЫХ ИСПЫТАНИЙ",
        "=" * 72,
        f"Дата запуска: {datetime.now().astimezone().isoformat(timespec='seconds')}",
        f"Папка исходных изображений: {Path(input_folder).resolve()}",
        f"Количество изображений: {len(files)}",
        f"Текст ЦВЗ: {message!r}",
        f"Сила встраивания: {strength}",
        f"Seed канала: {seed}",
        f"Рабочих процессов: {max_workers}",
        f"Методы: {', '.join(methods)}",
        f"FEC: {', '.join('Hamming(8,4)' if x else 'без FEC' for x in fec_options)}",
        f"Число сценариев канала: {len(channels)}",
        f"Всего испытаний: {total}",
        "",
        "ПРИМЕЧАНИЯ:",
        "- Встраивание и метрики стегоизображения вычисляются один раз на пару метод/FEC.",
        "- Исходный pHash вычисляется один раз на изображение.",
        "- PSNR/SSIM_received и pHash distance относятся к изображению после канала.",
        "- BER — доля отличающихся битов извлечённого потока относительно переданного.",
        "- CRC32 выявляет случайные ошибки, но не обеспечивает аутентичность.",
        "- Порядок записей отчёта сохраняет порядок исходных файлов независимо от порядка завершения процессов.",
        "- Ошибки отдельного испытания записываются; обработка продолжается.",
        "- Исключения отделены от фактически выполненных проверок.",
        "- Успех означает совпадение извлечённого UTF-8 сообщения и успешную CRC32-проверку.",
        "",
        "ДИАГНОСТИЧЕСКАЯ СВОДКА ПО СТАТУСАМ:",
        *[f"{key}: {value}" for key, value in sorted(status_counts.items())],
        f"Фактически выполнено проверок (без исключений): {executed}",
        f"Исключений/ошибок подготовки: {exceptions}",
        "",
        "СВОДКА ПО МЕТОДАМ И СТАТУСАМ:",
        *[f"{method} | {status}: {count}" for (method, status), count in sorted(by_method.items())],
        "",
        "СВОДКА ПО КАНАЛАМ И СТАТУСАМ:",
        *[f"{channel} | {status}: {count}" for (channel, status), count in sorted(by_channel.items())],
        "",
        "СВОДКА ПО FEC И СТАТУСАМ:",
        *[f"{fec} | {status}: {count}" for (fec, status), count in sorted(by_fec.items())],
        "",
    ]
    for index in range(1, len(files) + 1):
        lines.extend(results[index]["records"])
    lines.extend([
        "=" * 72,
        "ИТОГИ ПАКЕТНОГО ИСПЫТАНИЯ",
        f"Всего испытаний: {total}",
        f"Успешное извлечение и проверка: {successes}",
        f"Неуспешные испытания/исключения: {failures}",
        f"Доля успешных испытаний от всех запланированных: {(successes / total * 100):.2f}%" if total else "Доля успешных испытаний: n/a",
        f"Доля успешных среди фактически выполненных: {(successes / executed * 100):.2f}%" if executed else "Доля успешных среди фактически выполненных: n/a",
        f"Фактически выполнено проверок: {executed}",
        f"Исключений/ошибок подготовки: {exceptions}",
        f"Рабочих процессов: {max_workers}",
        f"Общее время: {elapsed:.3f} с",
        f"Средняя скорость: {total / elapsed:.2f} испытаний/с" if elapsed > 0 else "Средняя скорость: n/a",
        "",
        "Конец отчёта.",
    ])
    report = Path(report_path)
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text("\n".join(lines), encoding="utf-8")
    return {"report_path": str(report.resolve()), "total": total,
            "successes": successes, "failures": failures, "elapsed_s": elapsed,
            "max_workers": max_workers, "tests_per_second": total / elapsed if elapsed > 0 else 0.0}
