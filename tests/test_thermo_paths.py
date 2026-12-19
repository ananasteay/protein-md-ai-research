import contextlib
import io
import os
import stat
import tempfile
import unittest
from pathlib import Path

from protein_md.analysis import cli, thermo
from protein_md.gromacs.gmx import Gmx, GmxError

FAKE = """#!/bin/sh
# stands in for `gmx energy`: needs -f to exist from the working directory and writes -o there
while [ $# -gt 0 ]; do case "$1" in -f) f="$2";; -o) o="$2";; esac; shift; done
[ -f "$f" ] || { echo "Cannot open file $f" >&2; exit 1; }
printf '@ s0 legend "Temperature"\n0 300.0\n1 301.0\n' > "$o"
"""


class RelativePathTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name).resolve()
        (self.root / "runs").mkdir()
        (self.root / "runs" / "npt.edr").write_bytes(b"x")
        exe = self.root / "fake_gmx"
        exe.write_text(FAKE)
        exe.chmod(exe.stat().st_mode | stat.S_IXUSR)
        self.gmx = Gmx(str(exe))
        self.cwd = os.getcwd()
        os.chdir(self.root)
        self.addCleanup(os.chdir, self.cwd)

    def test_relative_edr_and_output_paths_work(self):
        out = thermo.extract(self.gmx, Path("runs/npt.edr"), ["Temperature"], Path("runs/npt.xvg"))
        self.assertEqual(out, self.root / "runs" / "npt.xvg")
        self.assertEqual(thermo.summarize(out)["Temperature"]["n"], 2)

    def test_absolute_paths_still_work(self):
        out = thermo.extract(self.gmx, self.root / "runs" / "npt.edr", ["Temperature"], self.root / "runs" / "a.xvg")
        self.assertTrue(out.exists())

    def test_cli_with_a_relative_edr_and_the_default_output(self):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = cli.main(["--gmx", self.gmx.exe, "thermo", "runs/npt.edr", "--terms", "Temperature"])
        self.assertEqual(rc, 0)
        self.assertTrue((self.root / "runs" / "npt.xvg").exists())
        self.assertIn("Temperature", buf.getvalue())

    def test_missing_edr_is_an_error_not_a_silent_success(self):
        with self.assertRaises(GmxError):
            thermo.extract(self.gmx, Path("runs/missing.edr"), ["Temperature"], Path("runs/m.xvg"))


if __name__ == "__main__":
    unittest.main()
