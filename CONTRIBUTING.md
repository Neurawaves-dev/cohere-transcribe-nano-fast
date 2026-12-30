# Contributing and reviewing changes

[Project home](README.md) · [Source map](docs/README.md) · [Benchmark procedure](docs/benchmarks.md) · [Audit and priorities](docs/repository-audit.md)

This engine favors changes that make **one real file** finish sooner on modest hardware **without hiding an output change**. A readable fix, a clear negative result or a reproducible profile is valuable even when a kernel does not win.

## Before editing

Choose one scope: user interface, native request/IO, CPU, packed CUDA, Vulkan, reference runner or measurement harness. Follow that area in the [source map](docs/README.md#follow-one-request). Record the starting revision, existing local changes and comparison configuration. Do not mix checkpoint types, use a personal recording as public evidence, or replace a working control while evaluating a candidate.

## Fast local checks

Run from the repository root. Build only the target you changed. The Studio tests use a synthetic process; the tooling unit tests exercise lightweight input/output and reporting helpers. Neither suite needs audio, model weights, a GPU or an interactive terminal:

```bash
./scripts/nano-studio --help
PYTHONPATH=src .venv/tui/bin/python -m unittest discover -s tests -p test_tui.py -v
# With Python and NumPy installed for the benchmark/packing tools:
PYTHONPATH=src python3 -m unittest discover -s tests -p test_tooling.py -v
git diff --check
```

Install the optional [Studio environment](docs/tui.md#launch) first. For native CLI changes use the [CPU build](docs/getting-started.md#cpu) and its `--help`; follow with a small local public fixture **when the required model assets are available**. A help screen does not test inference. For documentation changes, resolve links and heading fragments, parse examples against current CLI flags, and verify quoted results using the raw records. Say what you checked and what you could not run.

## Review gates

| Changing… | Check before calling it ready |
|---|---|
| CLI, JSONL or TUI | Old binaries without progress still work. stdout stays machine-readable; progress on stderr is opt-in. Cancellation must not enable export of a partial transcript. Verify compact and standard terminals. |
| Loader or quantization | Keep expected model/processor contracts and pack format explicit. Compare the correct weight path. Validate shape and scale layout, error reporting and repeated resident use. |
| CPU / CUDA / Vulkan arithmetic | Compare stock and candidate on identical inputs, prompts, threads, timestamps and modes. Record text + complete word intervals, not just length. If intermediate tolerances differ from output parity, say so. |
| Performance or memory | Cite changed stage, wall and engine latency, cold and warm conditions, memory measured (RSS/VRAM/allocation), thermal conditions and order-balanced controls. A lower microkernel time or a smaller allocation alone is not an end-to-end speedup. |
| Corpus or public artifacts | Use named, hash-pinned cases and preserve attribution. Exclude private audio, transcripts, model files, binaries, identifying paths and environment secrets. Check [license scope](docs/licensing.md) rather than assuming one blanket license. |

## A useful change description

1. **Problem and baseline:** who is affected, exact backend/mode, prior revision and evidence.
2. **Change:** the smallest useful implementation and why this is the right layer. Note defaults, new flags and fallback behavior.
3. **Correctness:** tests run, controls, exact/total counts, unmatched cases, timestamp agreement and known limitations. Report *official reference* separately from *stock packed*.
4. **Performance if relevant:** same-session comparison, first/steady timings, spread, power/clock state, raw sanitized record. Label no result, neutral and rejected outcomes honestly.
5. **Reviewer entry point:** link the small relevant diff, reproduction instructions, evidence and any follow-up. For hot-path experiments keep a comparable control, feature switch or easy revert until the gate passes.

Ready for a second pair of eyes? Start at [the audit and work queue](docs/repository-audit.md). It separates actionable source risks from future optimization ideas.
