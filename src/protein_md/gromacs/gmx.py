import os
import re
import shutil
import subprocess
import sys
from pathlib import Path


class GmxError(RuntimeError):
    pass


def tail(path: Path, n: int = 15) -> str:
    return "\n".join(path.read_text(errors="replace").splitlines()[-n:])


class Gmx:
    def __init__(self, exe: str | None = None):
        exe = exe or os.environ.get("GMX") or shutil.which("gmx")
        if not exe:
            raise GmxError("gmx not found on PATH; activate the md-research conda env or set GMX")
        self.exe = exe

    def version(self) -> str:
        out = subprocess.run([self.exe, "--version"], capture_output=True, text=True).stdout
        m = re.search(r"GROMACS version:\s*(\S+)", out)
        return m.group(1) if m else "unknown"

    def top_dir(self) -> Path:
        if os.environ.get("GMXLIB"):
            return Path(os.environ["GMXLIB"])
        out = subprocess.run([self.exe, "--version"], capture_output=True, text=True).stdout
        return Path(re.search(r"Data prefix:\s*(\S+)", out).group(1)) / "share/gromacs/top"

    def run(self, args: list, cwd: Path, log: Path, stdin: str | None = None) -> None:
        cmd = [self.exe, *map(str, args)]
        with open(log, "ab") as fh:
            fh.write(f"$ {' '.join(cmd)}\n".encode())
            fh.flush()
            proc = subprocess.run(cmd, cwd=cwd, input=stdin, text=True, stdout=fh, stderr=subprocess.STDOUT)
        if proc.returncode:
            raise GmxError(f"gmx {args[0]} failed (exit {proc.returncode}), log: {log}\n{tail(log)}")

    def mdrun(self, args: list, cwd: Path, log: Path) -> tuple[int, bool]:
        """Returns (returncode, interrupted). Ctrl-C reaches mdrun through the terminal's process
        group, which makes it write a final checkpoint; we only wait for it to finish."""
        cmd = [self.exe, "mdrun", *map(str, args)]
        if sys.platform == "darwin" and shutil.which("caffeinate"):
            cmd = ["caffeinate", "-i", *cmd]
        interrupted = False
        with open(log, "ab") as fh:
            fh.write(f"$ {' '.join(cmd)}\n".encode())
            fh.flush()
            proc = subprocess.Popen(cmd, cwd=cwd, stdout=fh, stderr=subprocess.STDOUT)
            while True:
                try:
                    proc.wait()
                    break
                except KeyboardInterrupt:
                    interrupted = True
        return proc.returncode, interrupted
