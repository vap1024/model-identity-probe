# Changelog

## Unreleased

- Verdict integrity: `MATCH` now requires at least one identity/tokenizer signal actually compared with the claim (a burn-only record is `INCONCLUSIVE`); a tokenizer tie that includes the claimed family, or a claimed family with no reference signature, no longer counts against the claim.
- `tokenizer_signature` and `parse_references` share one token-count rule: finite non-negative whole numbers only; numeric strings, fractions, negatives and non-finite values are rejected instead of coerced (an infinite count previously crashed `tokenizer_signature`).
- `check_probe` plain truths must match as a whole token: `A` in `Answer: B`, `NO` in `NOT SURE` and `0.05` in `10.05` no longer pass.
- `ladder_tier` counts only boolean `true` passes; cutoff answers tolerate surrounding whitespace.
- `load_results` validates the root object, the `records` list, and that every record is an object; tokenizer references are validated at load time.
- `parse_references` requires exactly three numeric values per family, rejects numeric strings and wrong-length lists, and names the family in validation errors.
- `burn_verdict` returns `UNKNOWN` for boolean, negative, non-numeric, and non-finite values.
- `tokenizer_signature` rejects boolean counts.
- Cutoff estimation skips non-dict entries and tolerates a non-list cutoff block; identity and ladder blocks of the wrong type are treated as absent, and a non-string `claimed_family` is treated as missing.
- `run_demo.py` reports load and render failures as `error: ...`, exits with code 2, and prints no traceback.

## v0.1.0 - 2026-11-01

- Initial public release: the offline probe battery (identity, token-burn, tokenizer, capability-ladder and cutoff fingerprints) with the two-signal verdict rule, synthetic demo and test suite.
