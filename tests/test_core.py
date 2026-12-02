import numpy as np
from stegozavr_lab.coding import make_packet, parse_packet, hamming84_encode, hamming84_decode
from stegozavr_lab.embedding import lsb_embed, lsb_extract
from stegozavr_lab.metrics import psnr


def test_utf8_packet_roundtrip():
    message = "StegoZavr: проверка кириллицы — ёжик 🛰"
    bits = make_packet(message)
    decoded, stats = parse_packet(bits)
    assert decoded == message and stats["crc_ok"]


def test_hamming84_single_bit_correction():
    data = "Тест SECDED".encode("utf-8")
    encoded = hamming84_encode(data)
    encoded[5] ^= 1
    decoded, stats = hamming84_decode(encoded)
    assert decoded == data
    assert stats["corrected_codewords"] == 1


def test_lsb_roundtrip():
    image = np.random.default_rng(1).integers(0, 256, (128, 128, 3), dtype=np.uint8)
    bits = make_packet("hello")
    stego = lsb_embed(image, bits)
    assert lsb_extract(stego, len(bits)) == bits
    assert psnr(image, stego) > 40



def test_dct_roundtrip_without_channel_distortion():
    from stegozavr_lab.embedding import embed, extract
    image = np.random.default_rng(31).integers(0, 256, (256, 256, 3), dtype=np.uint8)
    for fec in (False, True):
        bits = make_packet("DCT control test", fec)
        stego = embed(image, bits, "DCT", 18)
        received = extract(stego, len(bits), "DCT", 18)
        decoded, stats = parse_packet(received, fec)
        assert decoded == "DCT control test"
        assert stats["crc_ok"] is True
