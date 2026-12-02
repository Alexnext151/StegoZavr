"""Qt worker wrapper for batch experiments."""
from PySide6.QtCore import QObject, Signal, Slot
from .batch import run_batch


class BatchWorker(QObject):
    progress = Signal(int, int, str)
    completed = Signal(dict)
    failed = Signal(str)

    def __init__(self, input_folder, report_path, message, strength, seed=42, max_workers=1):
        super().__init__()
        self.input_folder = input_folder
        self.report_path = report_path
        self.message = message
        self.strength = strength
        self.seed = seed
        self.max_workers = max_workers

    @Slot()
    def run(self):
        try:
            result = run_batch(
                self.input_folder,
                self.report_path,
                self.message,
                strength=self.strength,
                seed=self.seed,
                max_workers=self.max_workers,
                progress_callback=lambda done, total, label: self.progress.emit(done, total, label),
            )
            self.completed.emit(result)
        except Exception as exc:
            self.failed.emit(f"{type(exc).__name__}: {exc}")
