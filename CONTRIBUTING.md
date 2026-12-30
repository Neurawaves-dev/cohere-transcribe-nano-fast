# Contributing

[Source map](docs/README.md) · [Benchmark procedure](docs/benchmarks.md) · [Audit](docs/repository-audit.md)

## Local checks

```bash
./scripts/nano-studio --help
PYTHONPATH=src .venv/tui/bin/python -m unittest discover -s tests -p test_tui.py -v
PYTHONPATH=src python3 -m unittest discover -s tests -p test_tooling.py -v
git diff --check
```

Studio requires [Textual](docs/tui.md#launch); tooling tests require NumPy. Both run without weights/GPU. Native changes require applicable build and public-fixture checks. Title the change with backend/scope. Attach exact version, environment, test result and any unverified behavior.

## Review gates

- CLI/protocol/UI: stdout contract, opt-in stderr progress, old-engine fallback, cancellation, compact/wide layout.
- Loader/quantization: weight identity, schema, shape, scales, repeated resident requests and fallback.
- Arithmetic: matched stock/candidate text, ordered word intervals, alignment errors, official-reference parity. Label intermediate tolerance changes.
- Performance: same input, weights, modes, prompt, threads; cold/warm wall and stage timings, RSS/VRAM, clocks/thermal state, matched A/B; report rejected or neutral results.
- Evidence: sanitized public fixture records, hashes, versioned commands and [license](docs/licensing.md). No weights, private audio, personal paths or exports.
- Docs: check local links/anchors, commands and numeric evidence. Avoid claims beyond measured scope.

[Open issues](docs/repository-audit.md).
