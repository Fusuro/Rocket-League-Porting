"""Runs ``python -m rlport`` commands in the background and reports their progress."""
from __future__ import annotations

import json
import os
import subprocess
import sys

from PyQt6.QtCore import QObject, QProcess, QProcessEnvironment, pyqtSignal

from .. import paths


class Job(QObject):
    progress = pyqtSignal(float, str)
    log = pyqtSignal(str, str)
    item = pyqtSignal(dict)
    finished = pyqtSignal(bool)

    def __init__(self, title: str, args: list, quiet: bool = False):
        super().__init__()
        self.title, self.args, self.quiet = title, args, quiet
        self.items, self.result, self.error, self.fraction, self.text = [], None, "", 0.0, "Waiting"
        self.cancelled, self.state, self._buf = False, "waiting", b""
        self.p = None

    def start(self):
        self.state = "running"
        self.p = QProcess(self)
        env = QProcessEnvironment.systemEnvironment()
        env.insert("PYTHONUNBUFFERED", "1")
        env.insert("PYTHONIOENCODING", "utf-8")
        self.p.setProcessEnvironment(env)
        self.p.setWorkingDirectory(paths.ROOT)
        self.p.readyReadStandardOutput.connect(self._out)
        self.p.finished.connect(self._end)
        self.p.errorOccurred.connect(self._failed)
        exe = sys.executable
        if exe.lower().endswith("pythonw.exe") and os.path.exists(exe[:-5] + ".exe"):
            exe = exe[:-5] + ".exe"
        self.p.start(exe, ["-m", "rlport", "--json", *self.args])

    def _failed(self, err):
        if err == QProcess.ProcessError.FailedToStart:
            self.error = "The background process could not start"
            self._finish(False)

    def _out(self):
        self._buf += bytes(self.p.readAllStandardOutput())
        *lines, self._buf = self._buf.split(b"\n")
        for line in lines:
            try:
                d = json.loads(line)
            except ValueError:
                continue
            t = d.pop("t", "")
            if t == "progress":
                self.fraction, self.text = d["f"], d["m"]
                self.progress.emit(d["f"], d["m"])
            elif t == "log":
                if d["level"] == "error":
                    self.error = d["m"]
                self.log.emit(d["level"], d["m"])
            elif t == "item":
                self.items.append(d)
                self.item.emit(d)
            elif t == "result":
                self.result = d["data"]

    def _end(self, code, status):
        self._out()
        err = bytes(self.p.readAllStandardError()).decode("utf-8", "replace").strip()
        if code and not self.error and not self.cancelled:
            self.error = err.splitlines()[-1] if err else f"The process ended with code {code}"
            self.log.emit("error", err or self.error)
        self._finish(code == 0 and status == QProcess.ExitStatus.NormalExit and not self.cancelled)

    def _finish(self, ok):
        if self.state in ("done", "failed", "cancelled"):
            return
        self.state = "cancelled" if self.cancelled else "done" if ok else "failed"
        self.finished.emit(ok)

    def cancel(self):
        self.cancelled = True
        if self.state == "waiting":
            self._finish(False)
        elif self.p is not None and self.p.state() != QProcess.ProcessState.NotRunning:
            pid = self.p.processId()
            if sys.platform == "win32" and pid:      # include a Blender started by the job
                subprocess.run(["taskkill", "/PID", str(pid), "/T", "/F"], capture_output=True, creationflags=subprocess.CREATE_NO_WINDOW)
            else:
                self.p.kill()


class Queue(QObject):
    changed = pyqtSignal()

    def __init__(self, limit=2):
        super().__init__()
        self.limit, self.jobs = limit, []

    def add(self, job: Job) -> Job:
        self.jobs.append(job)
        job.finished.connect(lambda _ok, j=job: self._done(j))
        self._pump()
        return job

    def _done(self, job):
        if job in self.jobs:
            self.jobs.remove(job)
        self._pump()

    def _pump(self):
        running = sum(j.state == "running" for j in self.jobs)
        for j in list(self.jobs):
            if running >= self.limit:
                break
            if j.state == "waiting":
                running += 1
                j.start()
        self.changed.emit()

    def cancel_all(self):
        for j in list(self.jobs)[::-1]:
            j.cancel()
