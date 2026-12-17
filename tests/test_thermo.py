import tempfile
import unittest
from pathlib import Path

import numpy as np

try:
    from protein_md.analysis import thermo
except ImportError:
    thermo = None

XVG = """# GROMACS energy output
@    title "GROMACS Energies"
@ s0 legend "Potential"
@ s1 legend "Temperature"
0.0 -100.0 300.0
1.0 -102.0 302.0
2.0 -104.0 298.0
3.0 -106.0 300.0
"""


@unittest.skipIf(thermo is None, "mdtraj not installed")
class XvgTest(unittest.TestCase):
    def test_read_and_summarize_with_equilibration_discard(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "e.xvg"
            path.write_text(XVG)
            legends, data = thermo.read_xvg(path)
            self.assertEqual(legends, ["Potential", "Temperature"])
            self.assertEqual(data.shape, (4, 3))
            full = thermo.summarize(path)
            tail = thermo.summarize(path, discard_fraction=0.5)
            self.assertAlmostEqual(full["Potential"]["mean"], -103.0)
            self.assertAlmostEqual(tail["Potential"]["mean"], -105.0)
            self.assertEqual(tail["Potential"]["n"], 2)
            self.assertAlmostEqual(full["Temperature"]["std"], float(np.std([300, 302, 298, 300], ddof=1)))


if __name__ == "__main__":
    unittest.main()
