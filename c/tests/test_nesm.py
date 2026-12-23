"""Offline compilation and optional MycNA integration."""
from importlib.util import find_spec
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
import nesm


class TestNesm(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.trace = Path(tmp.name) / "routes"
        self.out = self.trace.parent / "result"
        self.trace.write_text("".join(
            f"{2*i} 0 0 1:1\n{2*i+1} 0 1 {3 if i < 8 else 7}:1\n"
            for i in range(10)))
        self.command = [sys.executable, str(HERE / "coli"), "nesm", "--trace", str(self.trace),
                        "--out", str(self.out), "--engine", "qwen36", "--layers", "2", "--experts", "8"]

    def test_cli_holdout_and_separate_history(self):
        p = subprocess.run(self.command + ["--predictor", "transition"], check=True, capture_output=True)
        report = json.loads(p.stdout)
        self.assertEqual(report, json.loads((self.out / "nesm.json").read_text()))
        self.assertEqual(report["scores"]["transition"]["precision"], 0)
        self.assertEqual(report["scores"]["frequency"]["hints"], 2)
        self.assertEqual((self.out / "nesm.plan").read_text(), "NESM1 qwen36 2 8 1 1\n0 1 1 3\n")
        self.assertIn("1 7 2\n", (self.out / "nesm.start").read_text())
        p = subprocess.run(self.command, capture_output=True)
        self.assertNotEqual(p.returncode, 0)
        self.assertIn(b"output already exists", p.stderr)

    def test_bad_trace_or_missing_decode(self):
        for row in ("1 0 1 8:1", "1 0 1 3:nan", "x", "1 0 -1 3:1", "1 0 0 1", "1 0 0 1:1"):
            with self.subTest(row=row), self.assertRaises(ValueError):
                self.trace.write_text(row)
                nesm.memory(self.trace, 2, 8)

    def test_skip_batches_gaps_and_mtp(self):
        self.trace.write_text("0 0 0 2:1\n0 1 0 3:1\n1 0 1 5:1\n2 0 2 6:1\n"
                              "4 0 0 5:1\n6 0 1 5:1\n" + self.trace.read_text())
        pairs, counts = nesm.memory(self.trace, 2, 8)
        self.assertEqual(len(pairs), 10)
        self.assertNotIn((0, 2), counts)
        self.assertNotIn((2, 6), counts)

    def test_transition_depends_on_source_and_limits_budget(self):
        pairs = [((0, 3), (6, 2)), ((0, 4), (7, 5))] * 5
        table, scores = nesm.compile_tables(pairs, "transition", 1, 0, 0)
        self.assertEqual(table, {(0, 3): [2], (0, 4): [5]})
        self.assertEqual(scores["transition"]["precision"], 1)
        self.assertEqual(scores["frequency"]["precision"], 0.5)

    def test_unknown_source_is_not_guessed(self):
        metric = nesm.score({}, [((0, 1), (2,))])
        self.assertIsNone(metric["precision"])
        self.assertEqual(metric["covered"], 0)

    @unittest.skipUnless(find_spec("nesm_mycna"), "optional local MycNA package")
    def test_mycna_trains_and_exports_only_seen_labels(self):
        pairs = [((0, 900), (800, 4)), ((1, 17), (300, 555))] * 5
        table, scores = nesm.compile_tables(pairs, "mycna", 2, 2, 0)
        self.assertEqual(set(table[0, 900]), {4, 800})
        self.assertEqual(set(table[1, 17]), {300, 555})
        self.assertEqual(scores["mycna"]["precision"], 1)


if __name__ == "__main__":
    unittest.main()
