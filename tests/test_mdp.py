import unittest

from protein_md.gromacs import config, mdp, stages


def shipped():
    cfg = config.load_protocol()
    names = list(cfg["stages"])
    return ({n: stages.source_params(cfg, n) for n in names}, {n: bool(cfg["stages"][n].get("restrain")) for n in names})


class MdpValidationTest(unittest.TestCase):
    def setUp(self):
        self.params, self.restrained = shipped()

    def problems(self):
        return mdp.validate(self.params, self.restrained)

    def test_shipped_mdps_are_consistent(self):
        self.assertEqual(self.problems(), [])

    def test_thermostat_groups_are_protein_and_non_protein_with_matching_values(self):
        for stage in ("nvt", "npt", "md"):
            p = self.params[stage]
            self.assertEqual(p["tc_grps"].split(), ["Protein", "Non-Protein"])
            self.assertEqual(mdp.floats(p["tau_t"]), [1.0, 1.0])
            self.assertEqual(mdp.floats(p["ref_t"]), [300.0, 300.0])

    def test_single_group_is_rejected(self):
        self.params["md"]["tc_grps"] = "system"
        self.assertTrue(any("tc-grps" in p for p in self.problems()))

    def test_value_count_must_match_group_count(self):
        self.params["npt"]["tau_t"] = "1.0"
        self.params["nvt"]["ref_t"] = "300 310"
        found = self.problems()
        self.assertTrue(any("npt: tau_t" in p for p in found))
        self.assertTrue(any("nvt: ref_t" in p for p in found))

    def test_velocity_generation_outside_nvt_is_rejected(self):
        self.params["npt"]["gen_vel"] = "yes"
        self.assertTrue(any("velocities are generated in nvt only" in p for p in self.problems()))

    def test_seeds_must_not_be_hard_coded(self):
        self.params["nvt"]["gen_seed"] = "42"
        self.params["md"]["ld_seed"] = "42"
        found = self.problems()
        self.assertTrue(any("nvt: gen_seed" in p for p in found))
        self.assertTrue(any("md: ld_seed" in p for p in found))

    def test_charmm_nonbonded_settings_are_enforced_in_every_stage(self):
        self.params["em"]["vdw_modifier"] = "potential-shift"
        self.params["md"]["dispcorr"] = "EnerPres"
        self.params["npt"]["rvdw"] = "1.0"
        found = self.problems()
        self.assertTrue(any(p.startswith("em: vdw_modifier") for p in found))
        self.assertTrue(any(p.startswith("md: dispcorr") for p in found))
        self.assertTrue(any(p.startswith("npt: CHARMM needs rvdw_switch") for p in found))

    def test_restraint_define_must_match_stage_flag(self):
        self.params["md"]["define"] = "-DPOSRES"
        self.params["npt"].pop("define")
        found = self.problems()
        self.assertTrue(any(p.startswith("md: position-restraint") or "posres" in p for p in found))
        self.assertEqual(sum("restrain flag" in p for p in found), 2)

    def test_pressure_coupling_rules(self):
        self.params["md"]["pcoupl"] = "Parrinello-Rahman"
        self.params["nvt"]["pcoupl"] = "C-rescale"
        found = self.problems()
        self.assertTrue(any("md: pressure coupling must be C-rescale" in p for p in found))

    def test_all_restrained_stages_scale_references_with_com(self):
        for stage in ("npt",):
            self.assertEqual(self.params[stage]["refcoord_scaling"], "com")


class MdpTextTest(unittest.TestCase):
    def test_parse_normalises_names_and_strips_comments(self):
        p = mdp.parse("Tc-Grps = Protein  Non-Protein ; two\n; comment = 1\nref_t=300 300\n")
        self.assertEqual(p, {"tc_grps": "Protein Non-Protein", "ref_t": "300 300"})

    def test_render_keeps_other_lines_and_overrides_with_either_spelling(self):
        src = "dt = 0.002\nld-seed = -1\nnsteps = 10 ; keep\n"
        out = mdp.render(src, {"ld_seed": 7})
        self.assertEqual(mdp.parse(out), {"dt": "0.002", "nsteps": "10", "ld_seed": "7"})

    def test_thermostat_degrees_of_freedom_are_read_from_grompp_log(self):
        log = ("Number of degrees of freedom in T-Coupling group Protein is 11071.59\n"
               "Number of degrees of freedom in T-Coupling group non-Protein is 70428.41\n")
        self.assertEqual(mdp.coupling_groups(log), {"Protein": 11071.59, "non-Protein": 70428.41})


if __name__ == "__main__":
    unittest.main()
