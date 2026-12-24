"""Runs the filter pipeline in a separate process so heavy processing can never freeze the UI
(a thread would share Python's GIL with the interface). The worker keeps its own Project, so the
geometry/AO/noise caches persist between tweaks."""
import multiprocessing as mp
import threading
import traceback

from PySide6.QtCore import QObject, Signal


def _serve(req, rep):
    from ..project import Project
    from .. import pipeline as PL
    proj = None
    while True:
        try:
            msg = req.recv()
        except (EOFError, OSError):
            break
        kind = msg[0]
        if kind == "quit":
            break
        if kind == "open":
            try:
                proj = Project(msg[1])
                rep.send(("opened", msg[1]))
            except Exception:
                proj = None
                rep.send(("error", -1, traceback.format_exc()))
        elif kind == "layer":  # paint patch for an 'under' layer (applied before the filter)
            _, idx, name, y0, x0, patch, hw = msg
            if proj is not None:
                proj.paint.apply_patch(idx, name, y0, x0, patch, hw)
        elif kind == "clear_layers":
            if proj is not None:
                proj.paint.clear()
        elif kind == "process":
            _, job, sdict, enabled, locked, groups = msg
            if proj is None:
                rep.send(("error", job, "No file loaded in worker"))
                continue
            try:
                for s in proj.sources:
                    s.enabled = enabled.get(s.index, True)
                out = proj.process(PL.Settings.from_dict(sdict), locked, groups=groups)
                rep.send(("done", job, out))
            except Exception:
                rep.send(("error", job, traceback.format_exc()))


class ProcessClient(QObject):
    done = Signal(int, object)
    failed = Signal(int, str)

    def __init__(self, parent=None):
        super().__init__(parent)
        ctx = mp.get_context("spawn")
        self._req_r, self._req_w = ctx.Pipe(duplex=False)
        self._rep_r, self._rep_w = ctx.Pipe(duplex=False)
        self.proc = ctx.Process(target=_serve, args=(self._req_r, self._rep_w), daemon=True, name="PixelH8tr-worker")
        self.proc.start()
        self._lock = threading.Lock()
        self._reader = threading.Thread(target=self._read_loop, daemon=True)
        self._reader.start()

    def _read_loop(self):
        while True:
            try:
                msg = self._rep_r.recv()
            except (EOFError, OSError):
                self.failed.emit(-1, "Processing worker stopped unexpectedly")
                return
            if msg[0] == "done":
                self.done.emit(msg[1], msg[2])
            elif msg[0] == "error":
                self.failed.emit(msg[1], msg[2])

    def _send(self, msg):
        with self._lock:
            self._req_w.send(msg)

    def open(self, path):
        self._send(("open", path))

    def send_layer(self, idx, name, y0, x0, patch, hw):
        self._send(("layer", idx, name, y0, x0, patch, hw))

    def process(self, job, settings, enabled, locked, groups=None):
        self._send(("process", job, settings, enabled, locked, groups or {}))

    def alive(self):
        return self.proc.is_alive()

    def close(self):
        try:
            self._send(("quit",))
        except Exception:
            pass
        self.proc.join(2)
        if self.proc.is_alive():
            self.proc.terminate()
