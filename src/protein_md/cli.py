import sys

COMMAND_GROUPS = {
    "bg": ("protein_md.generative.cli", "Boltzmann generator on alanine dipeptide"),
    "smoke": ("protein_md.smoke", "installation check without reference data or checkpoints"),
    "analyze": ("protein_md.analysis.cli", "trajectory analysis and conformer selection"),
}


def main(argv=None) -> int:
    from importlib import import_module

    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] in COMMAND_GROUPS:
        return import_module(COMMAND_GROUPS[argv[0]][0]).main(argv[1:])
    from .gromacs.cli import main as gromacs_main

    return gromacs_main(argv)
