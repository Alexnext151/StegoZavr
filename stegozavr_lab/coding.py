"""Bit framing and Hamming(8,4) SECDED coding."""
import zlib

MAGIC = b"SZ01"


def bytes_to_bits(data: bytes) -> list[int]:
    return [(byte >> shift) & 1 for byte in data for shift in range(7, -1, -1)]


def bits_to_bytes(bits: list[int]) -> bytes:
    if len(bits) % 8:
        raise ValueError("Количество бит не кратно 8")
    out = bytearray()
    for i in range(0, len(bits), 8):
        value = 0
        for bit in bits[i:i + 8]:
            value = (value << 1) | (int(bit) & 1)
        out.append(value)
    return bytes(out)


def hamming84_encode(data: bytes) -> list[int]:
    """Extended Hamming(8,4): corrects 1 bit and detects 2 bits/codeword."""
    result: list[int] = []
    for byte in data:
        for nibble in (byte >> 4, byte & 0x0F):
            d1, d2, d3, d4 = ((nibble >> s) & 1 for s in (3, 2, 1, 0))
            p1, p2, p4 = d1 ^ d2 ^ d4, d1 ^ d3 ^ d4, d2 ^ d3 ^ d4
            word = [p1, p2, d1, p4, d2, d3, d4, 0]
            word[7] = sum(word[:7]) & 1
            result.extend(word)
    return result


def hamming84_decode(bits: list[int]) -> tuple[bytes, dict]:
    if len(bits) % 16:
        raise ValueError("Длина потока после Hamming(8,4) должна быть кратна 16")
    decoded = bytearray()
    corrected = detected_double = 0
    for i in range(0, len(bits), 8):
        w = [int(x) & 1 for x in bits[i:i + 8]]
        s1 = w[0] ^ w[2] ^ w[4] ^ w[6]
        s2 = w[1] ^ w[2] ^ w[5] ^ w[6]
        s4 = w[3] ^ w[4] ^ w[5] ^ w[6]
        syndrome = s1 | (s2 << 1) | (s4 << 2)
        overall = sum(w) & 1
        if syndrome and overall:
            w[syndrome - 1] ^= 1
            corrected += 1
        elif not syndrome and overall:
            w[7] ^= 1
            corrected += 1
        elif syndrome and not overall:
            detected_double += 1
        nibble = (w[2] << 3) | (w[4] << 2) | (w[5] << 1) | w[6]
        decoded.append(nibble)
    out = bytes((decoded[i] << 4) | decoded[i + 1] for i in range(0, len(decoded), 2))
    return out, {"corrected_codewords": corrected, "detected_double_errors": detected_double}


def make_packet(message: str, use_fec: bool = False) -> list[int]:
    payload = message.encode("utf-8")
    body = MAGIC + len(payload).to_bytes(4, "big") + payload
    body += (zlib.crc32(body) & 0xFFFFFFFF).to_bytes(4, "big")
    bits = bytes_to_bits(body)
    return hamming84_encode(body) if use_fec else bits


def parse_packet(bits: list[int], use_fec: bool = False) -> tuple[str, dict]:
    raw, fec_stats = (hamming84_decode(bits) if use_fec else (bits_to_bytes(bits[:len(bits)//8*8]), {}))
    if len(raw) < 12 or raw[:4] != MAGIC:
        raise ValueError("Маркер пакета не найден: данные повреждены или неверный алгоритм")
    length = int.from_bytes(raw[4:8], "big")
    end = 8 + length
    if len(raw) < end + 4:
        raise ValueError("Извлечённый пакет короче заявленной длины")
    body, crc = raw[:end], int.from_bytes(raw[end:end+4], "big")
    actual = zlib.crc32(body) & 0xFFFFFFFF
    if crc != actual:
        raise ValueError("CRC32 не совпадает: пакет повреждён")
    return raw[8:end].decode("utf-8"), {**fec_stats, "crc_ok": True, "payload_bytes": length}
