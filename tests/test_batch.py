import cv2
import numpy as np

from stegozavr_lab.batch import run_batch, discover_images, ChannelCase


def test_discover_images_ignores_non_images(tmp_path):
    image = np.full((96, 96, 3), 127, dtype=np.uint8)
    cv2.imwrite(str(tmp_path / "sample.png"), image)
    (tmp_path / "notes.txt").write_text("not an image", encoding="utf-8")
    assert [p.name for p in discover_images(tmp_path)] == ["sample.png"]


def test_batch_creates_text_report(tmp_path):
    source = tmp_path / "images"
    source.mkdir()
    image = np.random.default_rng(7).integers(0, 256, (128, 128, 3), dtype=np.uint8)
    cv2.imwrite(str(source / "frame.png"), image)
    report = tmp_path / "report.txt"

    result = run_batch(
        source,
        report,
        "Тест StegoZavr",
        methods=("LSB",),
        fec_options=(False,),
        channels=(
            type("Case", (), {"name": "без искажений", "amount": 0})(),
            type("Case", (), {"name": "гауссов шум", "amount": 0})(),
        ),
    )

    text = report.read_text(encoding="utf-8")
    assert result["total"] == 2
    assert "Тест StegoZavr" in text
    assert "ИТОГИ ПАКЕТНОГО ИСПЫТАНИЯ" in text
    assert "BER=" in text


def test_parallel_batch_matches_sequential_counts(tmp_path):
    source = tmp_path / "parallel_images"
    source.mkdir()
    rng = np.random.default_rng(19)
    cv2.imwrite(str(source / "a.png"), rng.integers(0, 256, (128, 128, 3), dtype=np.uint8))
    cv2.imwrite(str(source / "b.png"), rng.integers(0, 256, (128, 128, 3), dtype=np.uint8))
    cases = (ChannelCase("без искажений", 0),)

    sequential = run_batch(source, tmp_path / "seq.txt", "parallel test",
                           methods=("LSB",), fec_options=(False,), channels=cases,
                           max_workers=1)
    parallel = run_batch(source, tmp_path / "par.txt", "parallel test",
                         methods=("LSB",), fec_options=(False,), channels=cases,
                         max_workers=2)

    assert sequential["total"] == parallel["total"] == 2
    assert sequential["successes"] == parallel["successes"]
    assert sequential["failures"] == parallel["failures"]
    assert "Рабочих процессов: 2" in (tmp_path / "par.txt").read_text(encoding="utf-8")


def test_batch_reuses_embedded_image_for_multiple_channels(tmp_path, monkeypatch):
    import stegozavr_lab.batch as batch_module

    source = tmp_path / "cache_images"
    source.mkdir()
    image = np.random.default_rng(23).integers(0, 256, (128, 128, 3), dtype=np.uint8)
    cv2.imwrite(str(source / "cache.png"), image)
    original_embed = batch_module.embed
    calls = {"count": 0}

    def counted_embed(*args, **kwargs):
        calls["count"] += 1
        return original_embed(*args, **kwargs)

    monkeypatch.setattr(batch_module, "embed", counted_embed)
    cases = (ChannelCase("без искажений", 0), ChannelCase("гауссов шум", 2))
    result = batch_module.run_batch(source, tmp_path / "cache.txt", "cache test",
                                    methods=("LSB",), fec_options=(False,),
                                    channels=cases, max_workers=1)
    assert result["total"] == 2
    assert calls["count"] == 1



def test_channel_aliases_jpeg_and_lsb_errors():
    from stegozavr_lab.channel import apply_channel
    image = np.random.default_rng(41).integers(0, 256, (64, 64, 3), dtype=np.uint8)
    jpeg = apply_channel(image, "JPEG-сжатие", 80, 42)
    lsb = apply_channel(image, "ошибки LSB", 1.0, 42)
    assert jpeg.shape == image.shape
    assert lsb.shape == image.shape
    assert not np.array_equal(lsb, image)


def test_batch_report_separates_exceptions_from_checks(tmp_path):
    source = tmp_path / "summary_images"
    source.mkdir()
    image = np.random.default_rng(51).integers(0, 256, (128, 128, 3), dtype=np.uint8)
    cv2.imwrite(str(source / "one.png"), image)
    report = tmp_path / "summary.txt"
    result = run_batch(source, report, "summary test",
        methods=("LSB",), fec_options=(False,),
        channels=(ChannelCase("без искажений", 0), ChannelCase("JPEG-сжатие", 80),
                  ChannelCase("ошибки LSB", 1.0)))
    content = report.read_text(encoding="utf-8")
    assert result["total"] == 3
    assert "СВОДКА ПО КАНАЛАМ И СТАТУСАМ" in content
    assert "Фактически выполнено проверок" in content
    assert "JPEG-сжатие | ОШИБКА ПРОВЕРКИ" in content or "JPEG-сжатие | УСПЕХ" in content
