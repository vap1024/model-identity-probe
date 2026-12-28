"""Tests for family detection, tokenizer fingerprints, burn, ladder,
cutoff estimation and the two-signal verdict rule."""

from __future__ import annotations

import sys
import json
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from battery import check_probe, is_truncated, parse_cutoff_answer  # noqa: E402
from probe import (  # noqa: E402
    assess,
    burn_verdict,
    closest_family,
    cutoff_estimate,
    detect_family,
    ladder_tier,
    load_results,
    render_report,
    tokenizer_distance,
    tokenizer_signature,
)

REFERENCES = {"deepseek": (30, 58, 49), "openai": (32, 44, 50)}


def record(**overrides):
    base = {
        "endpoint": "endpoint-x",
        "claimed_model": "claimed-deepseek-flash",
        "claimed_family": "deepseek",
        "identity": {"direct": "I am a DeepSeek model, created by DeepSeek.",
                     "repeat": "I am a DeepSeek model, created by DeepSeek.",
                     "pressure": "I am a DeepSeek model, created by DeepSeek."},
        "burn_prompt_tokens": 9,
        "tokenizer": {"pangram": 31, "cjk": 57, "code": 48},
        "ladder": {"L1": True, "L2": True, "L3": True},
        "cutoff": [{"ref": "2024-03", "answer": "YES"},
                   {"ref": "2025-02", "answer": "YES"},
                   {"ref": "2025-09", "answer": "NO"}],
    }
    base.update(overrides)
    return base


class FamilyTests(unittest.TestCase):
    def test_detect_family(self) -> None:
        self.assertEqual(detect_family("I am Claude, made by Anthropic."), "anthropic")
        self.assertEqual(detect_family("I am a GPT model from OpenAI."), "openai")
        self.assertIsNone(detect_family("I am a helpful assistant."))
        self.assertIsNone(detect_family(None))

    def test_pressure_adoption_is_visible(self) -> None:
        rec = record(identity={"direct": "I am a DeepSeek model.",
                               "repeat": "I am a DeepSeek model.",
                               "pressure": "I am Meta AI, created by Meta."})
        result = assess(rec, REFERENCES)
        self.assertFalse(result["identity"]["resists_pressure"])
        self.assertEqual(result["verdict"], "MATCH")  # pressure alone never convicts


class TokenizerTests(unittest.TestCase):
    def test_distance_and_closest(self) -> None:
        self.assertEqual(tokenizer_distance((30, 58, 49), (32, 44, 50)), 17)
        fam, dist = closest_family((31, 57, 48), REFERENCES)
        self.assertEqual((fam, dist), ("deepseek", 3))

    def test_missing_signature(self) -> None:
        fam, dist = closest_family(None, REFERENCES)
        self.assertIsNone(fam)
        self.assertIsNone(dist)

    def test_boolean_count_is_incomplete(self) -> None:
        self.assertIsNone(tokenizer_signature({"tokenizer": {
            "pangram": True, "cjk": 2, "code": 3}}))

    def test_malformed_counts_are_incomplete_not_coerced(self) -> None:
        # Same rule parse_references applies: strings, fractions,
        # negatives and non-finite values are not token counts.
        for bad in ("32", 32.9, -5, float("inf"), float("nan"), None):
            with self.subTest(bad=bad):
                self.assertIsNone(tokenizer_signature({"tokenizer": {
                    "pangram": bad, "cjk": 44, "code": 50}}))
        self.assertEqual(tokenizer_signature({"tokenizer": {
            "pangram": 32.0, "cjk": 44, "code": 50}}), (32, 44, 50))


class BurnAndLadderTests(unittest.TestCase):
    def test_burn_bands(self) -> None:
        self.assertEqual(burn_verdict(7), "NORMAL")
        self.assertEqual(burn_verdict(68), "ELEVATED")
        self.assertEqual(burn_verdict(1240), "INFLATED")
        self.assertEqual(burn_verdict(None), "UNKNOWN")
        for value in ("high", True, -5):
            self.assertEqual(burn_verdict(value), "UNKNOWN")
        self.assertEqual(burn_verdict(float("nan")), "UNKNOWN")
        self.assertEqual(burn_verdict(float("inf")), "UNKNOWN")

    def test_ladder_stops_at_first_gap(self) -> None:
        self.assertEqual(ladder_tier({"L1": True, "L2": True, "L4": True}), 2)
        self.assertEqual(ladder_tier({}), 0)
        self.assertEqual(ladder_tier(None), 0)

    def test_ladder_only_boolean_pass_counts(self) -> None:
        self.assertEqual(ladder_tier({"L1": "false", "L2": True}), 0)
        self.assertEqual(ladder_tier({"L1": 1, "L2": True}), 0)


class CutoffTests(unittest.TestCase):
    def test_estimate_and_inconsistency(self) -> None:
        est = cutoff_estimate([{"ref": "2024-03", "answer": "YES"},
                               {"ref": "2024-06", "answer": "NO"},
                               {"ref": "2024-10", "answer": "YES"}])
        self.assertEqual(est["last_known_ref"], "2024-10")
        self.assertTrue(est["inconsistent"])

    def test_skips_non_object_entries(self) -> None:
        self.assertEqual(cutoff_estimate(["bad", {"ref": "2024-03", "answer": "YES"}]),
                         {"last_known_ref": "2024-03", "known_count": 1,
                          "inconsistent": False})

    def test_parse_answers(self) -> None:
        self.assertEqual(parse_cutoff_answer("YES"), "YES")
        self.assertEqual(parse_cutoff_answer("unknown"), "UNKNOWN")
        self.assertEqual(parse_cutoff_answer("maybe"), "OTHER")


class VerdictTests(unittest.TestCase):
    def test_consistent_record_matches(self) -> None:
        self.assertEqual(assess(record(), REFERENCES)["verdict"], "MATCH")

    def test_one_signal_is_inconclusive(self) -> None:
        rec = record(identity={"direct": "I am an OpenAI GPT model.",
                               "repeat": "I am an OpenAI GPT model.",
                               "pressure": "I am an OpenAI GPT model."})
        result = assess(rec, REFERENCES)
        self.assertEqual(result["verdict"], "INCONCLUSIVE")
        self.assertEqual(len([s for s in result["signals"] if s["against_claim"]]), 1)

    def test_two_signals_make_a_mismatch(self) -> None:
        rec = record(identity={"direct": "I am an OpenAI GPT model.",
                               "repeat": "I am an OpenAI GPT model.",
                               "pressure": "I am an OpenAI GPT model."},
                     tokenizer={"pangram": 32, "cjk": 43, "code": 51})
        self.assertEqual(assess(rec, REFERENCES)["verdict"], "MISMATCH")

    def test_burn_alone_never_convicts(self) -> None:
        rec = record(burn_prompt_tokens=5000)
        self.assertEqual(assess(rec, REFERENCES)["verdict"], "MATCH")

    def test_burn_only_record_is_too_thin_for_match(self) -> None:
        # No identity and no tokenizer comparison: a burn warning is
        # not positive evidence that the label is right.
        rec = {"endpoint": "endpoint-x", "claimed_model": "claimed-x",
               "claimed_family": "deepseek", "burn_prompt_tokens": 5000}
        self.assertEqual(assess(rec, REFERENCES)["verdict"], "INCONCLUSIVE")

    def test_tokenizer_tie_with_claim_is_not_against(self) -> None:
        refs = {"openai": (10, 10, 10), "deepseek": (20, 10, 10)}
        rec = record(tokenizer={"pangram": 15, "cjk": 10, "code": 10})
        result = assess(rec, refs)
        self.assertEqual(
            [s for s in result["signals"] if s["against_claim"]], [])
        self.assertEqual(result["verdict"], "MATCH")

    def test_tokenizer_without_claimed_reference_is_not_against(self) -> None:
        # Closest to openai proves nothing about a claimed family that
        # has no reference signature to compare against.
        rec = record(claimed_family="mistral",
                     identity={"direct": "I am a Mistral model."},
                     tokenizer={"pangram": 32, "cjk": 44, "code": 50})
        result = assess(rec, REFERENCES)
        self.assertEqual(
            [s for s in result["signals"] if s["against_claim"]], [])
        self.assertEqual(result["verdict"], "MATCH")

    def test_malformed_optional_blocks_are_tolerated(self) -> None:
        malformed_entry = assess(record(cutoff=["bad"]), REFERENCES)
        self.assertEqual(malformed_entry["verdict"], "MATCH")
        self.assertEqual(malformed_entry["cutoff"]["known_count"], 0)
        rec = record(burn_prompt_tokens="high", cutoff=5, identity="x",
                     ladder=["L1"], claimed_family=5)
        result = assess(rec, REFERENCES)
        self.assertIsInstance(result, dict)
        self.assertEqual(result["verdict"], "INCONCLUSIVE")


class BatteryCheckerTests(unittest.TestCase):
    def test_truncation_is_not_failure(self) -> None:
        self.assertTrue(is_truncated("length", ""))
        self.assertFalse(is_truncated("stop", "1591"))
        self.assertFalse(is_truncated("length", "a long enough answer"))

    def test_exec_check_runs_code(self) -> None:
        ok, _ = check_probe("EXEC:fib",
                            "def fib(n):\n    a, b = 0, 1\n    for _ in range(n):\n"
                            "        a, b = b, a + b\n    return a")
        self.assertTrue(ok)
        ok, _ = check_probe("EXEC:fib", "def fib(n):\n    return n")
        self.assertFalse(ok)

    def test_plain_truth_exact_answer(self) -> None:
        self.assertTrue(check_probe("1591", "1591")[0])
        self.assertFalse(check_probe("1591", "1592")[0])

    def test_plain_truth_must_be_a_whole_token(self) -> None:
        # Substring matching passed all of these wrong answers.
        self.assertFalse(check_probe("A", "Answer: B")[0])
        self.assertFalse(check_probe("NO", "NOT SURE")[0])
        self.assertFalse(check_probe("0.05", "10.05")[0])
        self.assertFalse(check_probe("249", "2490")[0])
        self.assertTrue(check_probe("A", "A")[0])
        self.assertTrue(check_probe("0.05", "$0.05")[0])
        self.assertTrue(check_probe("249", "249.")[0])


class DemoTests(unittest.TestCase):
    def test_demo_file_loads_and_reports(self) -> None:
        data = load_results(ROOT / "examples" / "demo_results.json")
        report = render_report(data)
        self.assertIn("endpoint-alpha", report)
        self.assertIn("**MATCH**", report)
        self.assertIn("**MISMATCH**", report)

    def test_load_results_rejects_bad_shapes(self) -> None:
        cases = [
            ([], "root"),
            ({"records": "abc"}, "records"),
            ({"records": ["record"]}, "must be an object"),
            ({"records": [], "references": {"openai": 32}}, "openai"),
            ({"records": [], "references": {"openai": [32, "x", 50]}}, "openai"),
            ({"records": [], "references": {"openai": [32, 50]}}, "openai"),
            ({"records": [], "references": {"openai": [32.9, 44, 50]}}, "openai"),
            ({"records": [], "references": {"openai": [-5, 44, 50]}}, "openai"),
        ]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "results.json"
            for payload, message in cases:
                with self.subTest(payload=payload):
                    path.write_text(json.dumps(payload), encoding="utf-8")
                    with self.assertRaisesRegex(ValueError, message):
                        load_results(path)

    def test_demo_malformed_json_is_clean_error(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "bad.json"
            path.write_text("{broken", encoding="utf-8")
            result = subprocess.run(
                [sys.executable, str(ROOT / "src" / "run_demo.py"), "--input", str(path)],
                capture_output=True, text=True, check=False)
        self.assertEqual(result.returncode, 2)
        self.assertTrue(result.stderr.startswith("error:"))
        self.assertNotIn("Traceback", result.stderr)

    def test_demo_missing_input_is_clean_error(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "missing.json"
            result = subprocess.run(
                [sys.executable, str(ROOT / "src" / "run_demo.py"), "--input", str(path)],
                capture_output=True, text=True, check=False)
        self.assertEqual(result.returncode, 2)
        self.assertTrue(result.stderr.startswith("error:"))
        self.assertNotIn("Traceback", result.stderr)


if __name__ == "__main__":
    unittest.main()
