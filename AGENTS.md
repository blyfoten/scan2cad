# AGENTS.md

Guidance for coding agents working in this repository.

**`CLAUDE.md` is the canonical document — read it first and in full.** It carries the
architecture, the pipeline stage order, the call-path traps, the AI provider conventions, and
the measurement discipline. This file exists so that agents which look for `AGENTS.md` by
convention find their way there; it deliberately does not restate that content, because two long
documents describing one codebase drift apart and then quietly disagree.

What is worth knowing before you open anything else:

- **Check the call path before editing.** Several modules on disk affect nothing.
  `vectorizer.py` and `ai_precision_reconstructor.py` are dead. `constraints.solve` is reached
  from two different places — `pipeline.py` for the CLI/UI/library, `observation.assemble` for
  the benchmark and tests — and changing one does not change the other. This repository has
  already shipped work that ran nowhere; `CLAUDE.md` lists the specific traps.

- **Optional dependencies degrade silently.** OCR, PDF rendering, AI providers and DWG
  conversion are each wrapped in a bare `except: pass`. Zero dimensions or missing AI metadata
  usually means an absent module or key, not a logic bug.

- **Measure before and after, on the corpus, and report the number you got.** `pytest -q` (117
  tests) proves nothing about output quality. `scan2cad.self_improvement.backend_compare` scores
  the real sheets. A change that improves one backend can break another through shared code —
  that has happened here, silently, with plausible-looking geometry and no error.

- **Never let a metric pass for lack of evidence.** `quality` returns `available=False` and is
  excluded from the aggregate rather than scoring 1.0, and every tolerance is capped so it
  cannot widen until it matches anything. Both rules exist because the metrics once returned
  their best scores on the worst drawing in the corpus. Read a score next to its coverage.

- **Refusing to answer beats guessing.** A wrong scale, a fabricated dimension or an invented
  wall thickness is invisible in the output and corrupts everything downstream. `snap_to_set`
  reports a residual and a `matched` flag and leaves an unmatched measurement untouched;
  `parse_dimension_string` is strict on purpose. Keep it that way.

- **Run the app, not just the tests.** `python -m scan2cad.ui.app` serves a studio on
  `127.0.0.1:8000` that overlays the reconstruction on the source sheet. Several real defects in
  this codebase — furniture traced as walls, room labels attached to the wrong rooms,
  non-orthogonal room polygons — were visible there in seconds and invisible in every number.
