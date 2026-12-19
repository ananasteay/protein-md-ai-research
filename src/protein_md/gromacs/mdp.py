import re

GROUP_NAMES = ("Protein", "Non-Protein")


def key(name: str) -> str:
    """GROMACS treats '-' and '_' and letter case in parameter names as equivalent."""
    return name.strip().lower().replace("-", "_")


def parse(text: str) -> dict[str, str]:
    params = {}
    for line in text.splitlines():
        body = line.split(";", 1)[0]
        if "=" in body:
            name, value = body.split("=", 1)
            params[key(name)] = " ".join(value.split())
    return params


def render(text: str, overrides: dict[str, object]) -> str:
    """Drop existing assignments of the overridden parameters and append them in one marked block."""
    wanted = {key(k) for k in overrides}
    kept = []
    for line in text.splitlines():
        body = line.split(";", 1)[0]
        if "=" in body and key(body.split("=", 1)[0]) in wanted:
            continue
        kept.append(line)
    block = ["", "; --- set per replica/stage by protein_md.gromacs.stages; do not edit by hand ---"]
    block += [f"{k:<24}= {v}" for k, v in overrides.items()]
    return "\n".join(kept).rstrip("\n") + "\n" + "\n".join(block) + "\n"


def nsteps_for_length(params: dict[str, str], length_ns: float) -> int:
    dt = float(params["dt"])
    steps = round(length_ns * 1000.0 / dt)
    if steps < 1 or abs(steps * dt - length_ns * 1000.0) > 1e-6 * max(1.0, length_ns * 1000.0):
        raise ValueError(f"length {length_ns} ns is not a whole number of {dt} ps steps")
    return steps


def floats(value: str) -> list[float]:
    return [float(v) for v in value.split()]


def validate(mdps: dict[str, dict[str, str]], restrained: dict[str, bool], groups: tuple[str, ...] = GROUP_NAMES,
            ref_t: float = 300.0) -> list[str]:
    """Return human-readable problems for the equilibration/production MDPs of one protocol."""
    problems = []

    def need(stage, name, ok, message):
        if not ok:
            problems.append(f"{stage}: {message}")

    def charmm_nonbonded(stage, p):
        for name, expected in {"coulombtype": "pme", "vdw_modifier": "force-switch", "dispcorr": "no"}.items():
            need(stage, name, p.get(name, "").lower() == expected, f"{name} must be {expected} for CHARMM, got {p.get(name)!r}")
        rvdw, rcoul, switch = (float(p.get(k, "nan")) for k in ("rvdw", "rcoulomb", "rvdw_switch"))
        need(stage, "cutoffs", switch < rvdw == rcoul and rvdw >= 1.2, "CHARMM needs rvdw_switch < rvdw = rcoulomb >= 1.2 nm")
        need(stage, "constraints", p.get("constraints") == "h-bonds", "constraints must be h-bonds")

    for stage, p in mdps.items():
        charmm_nonbonded(stage, p)
        if p.get("integrator") == "steep":
            need(stage, "emtol", "emtol" in p and "nsteps" in p, "steepest descent needs emtol and nsteps")
            continue
        grps = p.get("tc_grps", "").split()
        need(stage, "tc-grps", grps == list(groups), f"tc-grps is {grps}, expected {list(groups)}")
        need(stage, "tau_t", len(floats(p.get("tau_t", ""))) == len(grps) and all(t > 0 for t in floats(p.get("tau_t", "0"))),
             "tau_t must give one positive value per tc-grp")
        temps = floats(p.get("ref_t", ""))
        need(stage, "ref_t", len(temps) == len(grps) and all(abs(t - ref_t) < 1e-9 for t in temps),
             f"ref_t must give {ref_t} K once per tc-grp, got {temps}")
        need(stage, "tcoupl", p.get("tcoupl", "").lower() in {"v-rescale", "nose-hoover"},
             "tcoupl must be a canonical-ensemble thermostat (V-rescale or Nose-Hoover)")
        need(stage, "pbc", p.get("pbc", "xyz") == "xyz", "pbc must be xyz")
        need(stage, "dt", float(p.get("dt", "nan")) <= 0.002 + 1e-12, "dt above 2 fs is not supported with h-bond constraints")
        need(stage, "posres", ("-DPOSRES" in p.get("define", "").split()) == restrained[stage],
             "position-restraint define must match the stage's restrain flag")
        need(stage, "gen_vel", (p.get("gen_vel", "no") == "yes") == (stage == "nvt"),
             "velocities are generated in nvt only; later stages must continue from the checkpoint")
        need(stage, "continuation", (p.get("continuation", "no") == "yes") == (stage != "nvt"),
             "continuation must be yes after nvt and no in nvt")
        if p.get("gen_vel") == "yes":
            need(stage, "gen_temp", abs(float(p.get("gen_temp", "nan")) - ref_t) < 1e-9, "gen_temp must equal ref_t")
            need(stage, "gen_seed", "gen_seed" not in p, "gen_seed is injected per replica; remove it from the MDP")
        need(stage, "ld_seed", "ld_seed" not in p, "ld_seed is injected per replica; remove it from the MDP")
        if p.get("pcoupl", "no").lower() != "no":
            need(stage, "pcoupl", p["pcoupl"].lower() == "c-rescale", "pressure coupling must be C-rescale")
            need(stage, "refcoord_scaling", p.get("refcoord_scaling") == "com" or not restrained[stage],
                 "restrained NPT needs refcoord_scaling = com")
            need(stage, "tau_p", float(p.get("tau_p", "0")) >= 2.0, "tau_p below 2 ps is too stiff for C-rescale")
        else:
            need(stage, "pcoupl", stage == "nvt", "only nvt runs without pressure coupling")
    return problems


GROMPP_DOF = re.compile(r"Number of degrees of freedom in T-Coupling group (\S+) is ([0-9.]+)")


def coupling_groups(grompp_log: str) -> dict[str, float]:
    return {m.group(1): float(m.group(2)) for m in GROMPP_DOF.finditer(grompp_log)}
