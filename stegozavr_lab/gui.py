import os
import sys
from pathlib import Path
from PySide6.QtCore import Qt, QThread, QTimer
from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import (QApplication, QMainWindow, QWidget, QLabel, QPushButton,
    QFileDialog, QVBoxLayout, QHBoxLayout, QGridLayout, QComboBox, QCheckBox,
    QLineEdit, QPlainTextEdit, QSpinBox, QDoubleSpinBox, QMessageBox, QGroupBox, QProgressBar)
from .batch import recommended_worker_count
from .experiment import Experiment
from .batch_worker import BatchWorker


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("StegoZavr Experiment — исследовательский стенд")
        self.resize(1120, 760)
        self.exp = Experiment()
        self.path = None
        self.batch_folder = None
        self.batch_thread = None
        self.batch_worker = None
        root = QWidget(); self.setCentralWidget(root)
        layout = QVBoxLayout(root)
        top = QHBoxLayout()
        self.path_label = QLabel("Изображение не загружено")
        load_btn = QPushButton("Загрузить изображение")
        load_btn.clicked.connect(self.load_image)
        top.addWidget(load_btn); top.addWidget(self.path_label, 1)
        layout.addLayout(top)

        controls = QGroupBox("Параметры эксперимента")
        grid = QGridLayout(controls)
        self.method = QComboBox(); self.method.addItems(["LSB", "DCT", "DWT"])
        self.fec = QCheckBox("Hamming(8,4) SECDED")
        self.strength = QDoubleSpinBox(); self.strength.setRange(2, 80); self.strength.setValue(18); self.strength.setSuffix(" — сила встраивания")
        self.message = QPlainTextEdit(); self.message.setPlaceholderText("Введите текст ЦВЗ (поддерживается UTF-8, включая кириллицу)…"); self.message.setMaximumHeight(80)
        grid.addWidget(QLabel("Метод"), 0, 0); grid.addWidget(self.method, 0, 1)
        grid.addWidget(self.fec, 0, 2); grid.addWidget(self.strength, 0, 3)
        grid.addWidget(QLabel("Сообщение"), 1, 0); grid.addWidget(self.message, 1, 1, 1, 3)
        layout.addWidget(controls)

        batch_box = QGroupBox("Автоматизированные пакетные испытания")
        batch_layout = QGridLayout(batch_box)
        self.batch_folder_label = QLabel("Папка с изображениями не выбрана")
        self.batch_folder_btn = QPushButton("Выбрать папку с изображениями")
        self.batch_folder_btn.clicked.connect(self.choose_batch_folder)
        self.batch_run_btn = QPushButton("Запустить пакетные испытания")
        self.batch_run_btn.clicked.connect(self.start_batch)
        self.batch_progress = QProgressBar()
        self.batch_progress.setRange(0, 100)
        self.batch_progress.setValue(0)
        self.batch_status = QLabel("Будут проверены LSB, DCT, DWT; FEC включён/выключен; 13 сценариев канала.")
        self.worker_count = QSpinBox()
        self.worker_count.setRange(1, max(1, os.cpu_count() or 1))
        self.worker_count.setValue(recommended_worker_count())
        self.worker_count.setToolTip("Количество независимых процессов. Для Ryzen 7 3700X начните с 8.")
        self.resource_status = QLabel("CPU: — | RAM: —")
        batch_layout.addWidget(self.batch_folder_btn, 0, 0)
        batch_layout.addWidget(self.batch_folder_label, 0, 1, 1, 3)
        batch_layout.addWidget(QLabel("Рабочие процессы:"), 1, 0)
        batch_layout.addWidget(self.worker_count, 1, 1)
        batch_layout.addWidget(self.batch_run_btn, 1, 2)
        batch_layout.addWidget(self.batch_progress, 1, 3)
        batch_layout.addWidget(self.batch_status, 2, 0, 1, 3)
        batch_layout.addWidget(self.resource_status, 2, 3)
        self.resource_timer = QTimer(self)
        self.resource_timer.timeout.connect(self.update_resource_status)
        self.resource_timer.start(1500)
        self.update_resource_status()
        layout.addWidget(batch_box)

        actions = QHBoxLayout()
        self.embed_btn = QPushButton("1. Встроить ЦВЗ"); self.embed_btn.clicked.connect(self.do_embed)
        self.save_btn = QPushButton("Сохранить стегоизображение"); self.save_btn.clicked.connect(self.save_stego)
        self.channel_mode = QComboBox(); self.channel_mode.addItems(["без искажений", "гауссов шум", "импульсный шум", "JPEG-сжатие", "размытие", "изменение яркости", "ошибки LSB"])
        self.amount = QDoubleSpinBox(); self.amount.setRange(0, 100); self.amount.setValue(20); self.amount.setToolTip("Шум: σ; JPEG: качество; импульсный шум/ошибки LSB: процент; размытие: размер ядра; яркость: уровень")
        self.apply_channel_btn = QPushButton("2. Применить канал"); self.apply_channel_btn.clicked.connect(self.do_channel)
        self.extract_btn = QPushButton("3. Извлечь и проверить"); self.extract_btn.clicked.connect(self.do_extract)
        for w in (self.embed_btn, self.save_btn, self.channel_mode, self.amount, self.apply_channel_btn, self.extract_btn): actions.addWidget(w)
        layout.addLayout(actions)

        images = QHBoxLayout()
        self.original_view = self.make_view("Исходное изображение")
        self.result_view = self.make_view("Результат / принятое изображение")
        images.addWidget(self.original_view[0], 1); images.addWidget(self.result_view[0], 1)
        layout.addLayout(images, 1)
        bottom = QHBoxLayout()
        self.output = QPlainTextEdit(); self.output.setReadOnly(True); self.output.setPlaceholderText("Результат извлечения сообщения")
        self.stats = QPlainTextEdit(); self.stats.setReadOnly(True); self.stats.setPlaceholderText("Метрики эксперимента")
        bottom.addWidget(self.output, 1); bottom.addWidget(self.stats, 1)
        layout.addLayout(bottom)
        self.statusBar().showMessage("Готово. Загрузите тестовое изображение.")

    def make_view(self, title):
        box = QGroupBox(title); v = QVBoxLayout(box)
        label = QLabel("Нет изображения"); label.setAlignment(Qt.AlignCenter); label.setMinimumSize(320, 220)
        label.setStyleSheet("QLabel { background: #20242a; color: #cbd5e1; }")
        v.addWidget(label); return box, label

    def show_image(self, image, target):
        import cv2
        from PySide6.QtGui import QImage
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb.shape
        qimg = QImage(rgb.data, w, h, ch*w, QImage.Format_RGB888).copy()
        pix = QPixmap.fromImage(qimg).scaled(target.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation)
        target.setPixmap(pix)

    def choose_batch_folder(self):
        folder = QFileDialog.getExistingDirectory(self, "Выберите папку с тестовыми изображениями", "")
        if folder:
            self.batch_folder = folder
            self.batch_folder_label.setText(folder)
            self.batch_status.setText("Папка выбрана. Поддерживаются PNG, BMP, JPG, TIFF и PGM; вложенные папки также обрабатываются.")

    def start_batch(self):
        if not self.batch_folder:
            return self.error("Сначала выберите папку с тестовыми изображениями")
        message = self.message.toPlainText()
        if not message:
            return self.error("Введите текст ЦВЗ в поле «Сообщение»")
        default_report = str(Path(self.batch_folder) / "StegoZavr_batch_report.txt")
        report_path, _ = QFileDialog.getSaveFileName(
            self, "Сохранить текстовый отчёт", default_report, "Текстовый отчёт (*.txt)")
        if not report_path:
            return
        if not report_path.lower().endswith(".txt"):
            report_path += ".txt"

        self.batch_run_btn.setEnabled(False)
        self.batch_folder_btn.setEnabled(False)
        self.worker_count.setEnabled(False)
        self.batch_progress.setRange(0, 100)
        self.batch_progress.setValue(0)
        self.batch_status.setText("Подготовка пакетного испытания…")

        self.batch_thread = QThread(self)
        self.batch_worker = BatchWorker(
            self.batch_folder, report_path, message, self.strength.value(), seed=42,
            max_workers=self.worker_count.value())
        self.batch_worker.moveToThread(self.batch_thread)
        self.batch_thread.started.connect(self.batch_worker.run)
        self.batch_worker.progress.connect(self.on_batch_progress)
        self.batch_worker.completed.connect(self.on_batch_done)
        self.batch_worker.failed.connect(self.on_batch_failed)
        self.batch_worker.completed.connect(self.batch_thread.quit)
        self.batch_worker.failed.connect(self.batch_thread.quit)
        self.batch_thread.finished.connect(self.batch_worker.deleteLater)
        self.batch_thread.finished.connect(self.batch_thread.deleteLater)
        self.batch_thread.start()

    def on_batch_progress(self, done, total, label):
        percent = int(done * 100 / total) if total else 0
        self.batch_progress.setValue(percent)
        self.batch_status.setText(f"{done}/{total}: {label}")

    def on_batch_done(self, result):
        self.batch_run_btn.setEnabled(True)
        self.batch_folder_btn.setEnabled(True)
        self.worker_count.setEnabled(True)
        self.batch_progress.setValue(100)
        self.batch_status.setText(
            f"Готово: успешно {result['successes']} из {result['total']}; ошибок {result['failures']}. "
            f"Отчёт: {result['report_path']}"
        )
        QMessageBox.information(
            self, "Пакетные испытания завершены",
            f"Всего испытаний: {result['total']}\n"
            f"Успешно: {result['successes']}\n"
            f"Неуспешно: {result['failures']}\n"
            f"Время: {result['elapsed_s']:.2f} с\n"
            f"Рабочих процессов: {result.get('max_workers', 1)}\n"
            f"Скорость: {result.get('tests_per_second', 0):.2f} испытаний/с\n\n"
            f"Отчёт сохранён в файл:\n{result['report_path']}"
        )

    def on_batch_failed(self, error_text):
        self.batch_run_btn.setEnabled(True)
        self.batch_folder_btn.setEnabled(True)
        self.worker_count.setEnabled(True)
        self.batch_status.setText("Пакетное испытание не запущено: " + error_text)
        self.error(error_text)

    def update_resource_status(self):
        try:
            import psutil
            cpu = psutil.cpu_percent(interval=None)
            mem = psutil.virtual_memory()
            used_gb = mem.used / (1024 ** 3)
            total_gb = mem.total / (1024 ** 3)
            self.resource_status.setText(f"CPU: {cpu:.0f}% | RAM: {used_gb:.1f}/{total_gb:.1f} ГБ")
        except Exception:
            self.resource_status.setText("Мониторинг ресурсов: установите psutil")

    def load_image(self):
        path, _ = QFileDialog.getOpenFileName(self, "Выберите изображение", "", "Images (*.png *.bmp *.jpg *.jpeg *.tif *.tiff)")
        if not path: return
        try:
            w, h = self.exp.load(path); self.path = path
            self.path_label.setText(f"{Path(path).name} — {w}×{h}")
            self.show_image(self.exp.original, self.original_view[1])
            self.result_view[1].clear(); self.result_view[1].setText("Ожидание обработки")
            self.statusBar().showMessage("Изображение загружено")
        except Exception as e: self.error(e)

    def do_embed(self):
        try:
            result, stats = self.exp.embed_message(self.message.toPlainText(), self.method.currentText(), self.fec.isChecked(), self.strength.value())
            self.show_image(result, self.result_view[1]); self.write_stats(stats)
            self.statusBar().showMessage("ЦВЗ встроен")
        except Exception as e: self.error(e)

    def save_stego(self):
        if self.exp.stego is None: return self.error("Сначала выполните встраивание")
        path, _ = QFileDialog.getSaveFileName(self, "Сохранить стегоизображение", "stego.png", "PNG (*.png);;BMP (*.bmp)")
        if path:
            try: self.exp.save(self.exp.stego, path); self.statusBar().showMessage(f"Сохранено: {path}")
            except Exception as e: self.error(e)

    def do_channel(self):
        try:
            image = self.exp.channel(self.channel_mode.currentText(), self.amount.value())
            self.show_image(image, self.result_view[1]); self.write_stats(self.exp.last_stats)
            self.statusBar().showMessage("Модель канала применена")
        except Exception as e: self.error(e)

    def do_extract(self):
        try:
            message, stats = self.exp.extract_message()
            self.output.setPlainText(message)
            self.write_stats(self.exp.last_stats)
            self.statusBar().showMessage("Пакет извлечён; CRC32 подтверждён")
        except Exception as e:
            self.output.setPlainText(f"Ошибка извлечения/проверки: {e}")
            self.write_stats(self.exp.last_stats)
            self.statusBar().showMessage("Извлечение не удалось")

    def write_stats(self, stats):
        self.stats.setPlainText("\n".join(f"{k}: {v:.4f}" if isinstance(v, float) else f"{k}: {v}" for k, v in stats.items()))

    def error(self, e): QMessageBox.critical(self, "Ошибка", str(e))


def main():
    app = QApplication(sys.argv)
    win = MainWindow(); win.show()
    sys.exit(app.exec())
