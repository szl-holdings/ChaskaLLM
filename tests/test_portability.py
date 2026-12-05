# SPDX-License-Identifier: Apache-2.0
"""Tests for the additive FA4/TK portability shim (kernel verdicts only)."""
from __future__ import annotations

import hashlib
import unittest

from chaskallm_ops import portability as P
from chaskallm_ops.corpus_admission import REPORT_SCHEMA


class PortabilityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.reports = P.build_reports()
        cls.verdicts = P.verify_reports(cls.reports)

    def test_schema_and_admission_honest(self) -> None:
        rep = P.portability_report()
        self.assertEqual(rep["schema"], P.PORTABILITY_SCHEMA)
        self.assertEqual(rep["production_admission"], "NOT_EVALUATED")
        self.assertEqual(rep["lambda_status"], "NOT_PRESENT_IN_KERNEL")

    def test_ten_probes_and_verdicts_ok(self) -> None:
        self.assertEqual(len(self.reports), 10)
        self.assertTrue(self.verdicts["ok"])
        self.assertEqual(self.verdicts["checks"], 10)

    def test_parity_digest_deterministic_across_builds(self) -> None:
        self.assertEqual(P.parity_digest(P.build_reports()), P.parity_digest(P.build_reports()))
        self.assertEqual(self.verdicts["parity_digest"], P.parity_digest(self.reports))

    def test_kernel_verdicts_recorded_not_computed(self) -> None:
        recomputed = P.build_reports()
        self.assertEqual(self.reports, recomputed)
        statuses = [r["status"] for r in self.reports]
        self.assertEqual(statuses[0], "VALID")
        self.assertEqual(statuses[1], "VALID")
        self.assertEqual(statuses[2:], ["INVALID"] * 8)

    def test_no_execution_flags_true(self) -> None:
        for r in self.reports:
            self.assertIs(r["training_executed"], False)
            self.assertIs(r["execution_authority"], False)
            self.assertIs(r["publication_eligible"], False)

    def test_report_schema_constant_untouched(self) -> None:
        for r in self.reports:
            self.assertEqual(r["schema"], REPORT_SCHEMA)

    def test_manifest_path_normalized_to_basename(self) -> None:
        for r in self.reports:
            self.assertEqual(r["manifest"]["path"], "manifest.json")

    def test_fail_closed_on_drifted_report(self) -> None:
        bad = [dict(r) for r in self.reports]
        bad[3] = dict(bad[3])
        bad[3]["status"] = "VALID"  # lie about a kernel INVALID verdict
        with self.assertRaises(ValueError):
            P.verify_reports(bad)

    def test_fail_closed_on_short_list(self) -> None:
        with self.assertRaises(ValueError):
            P.verify_reports(self.reports[:-1])

    def test_fail_closed_on_execution_flag_lie(self) -> None:
        bad = [dict(r) for r in self.reports]
        bad[0] = dict(bad[0])
        bad[0]["training_executed"] = True
        with self.assertRaises(ValueError):
            P.verify_reports(bad)

    def test_strict_canon_rejects_nonfinite_and_dupes(self) -> None:
        with self.assertRaises(ValueError):
            P.canon(float("nan"))
        with self.assertRaises(ValueError):
            P.canon(float("inf"))
        with self.assertRaises(ValueError):
            P.strict_loads('{"x":1,"x":2}')
        with self.assertRaises(ValueError):
            P.strict_loads("Infinity")

    def test_self_hash_matches_file_bytes(self) -> None:
        with open(P.__file__, "rb") as fh:
            self.assertEqual(P.self_hash(), hashlib.sha256(fh.read()).hexdigest())

    def test_relpath_is_posix_and_run_relative(self) -> None:
        rel = P.self_relpath()
        self.assertNotIn(chr(92), rel)
        self.assertTrue(rel.endswith("portability.py"))

    def test_probe_engines_ten_controls_all_pass(self) -> None:
        engines = P.probe_engines()
        self.assertEqual(len(engines), 10)
        self.assertTrue(all(p for _, p in engines),
                        [n for n, p in engines if not p])

    def test_probe_machine_number_or_unavailable(self) -> None:
        m = P.probe_machine()
        self.assertTrue((isinstance(m, int) and m > 0) or m == "UNAVAILABLE")

    def test_report_shape(self) -> None:
        rep = P.portability_report()
        for key in ("schema", "module_relpath", "self_hash", "production_admission",
                    "lambda_status", "unsigned_posture", "verdicts", "probe_engines",
                    "probe_machine"):
            self.assertIn(key, rep)
        self.assertEqual(len(rep["probe_engines"]), 10)
        self.assertEqual(rep["verdicts"]["count"], 10)


if __name__ == "__main__":
    unittest.main()
