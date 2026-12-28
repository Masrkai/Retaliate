# Rules

## REPO

Don't:

- upload binary files or redistribute datasets including:
  - imgs except for SVGs
  - docs except for markdown and typst

Be sure to use a standalone branch for your respective work/feature

---

## Plan Ahead Of Time

Don't do X before discussing it with at least 2 peers and put docs for everything you intend to do before actually doing it

---

## Mandatory stack (canonical)

This section is the single home for the stack mandate. Other docs link
here instead of restating or contradicting it.

Use, from start to finish and for performance reasons:

- JAX instead of PyTorch or TensorFlow - for training, environment
  stepping, and in-game inference. No PyTorch/TensorFlow dependencies in
  new work.
- Polars instead of pandas - for DataFrames and all other operations
  that would otherwise use pandas. No pandas dependencies in new work.

---

## Documentation DRY rule

- Every fact, table, parameter, and decision has exactly one canonical
  home file (see the map in `docs/setting1.md`). Other files link to it and
  keep at most a one-paragraph summary - they do not restate the detail.
- Before adding detail to a doc, check whether a specialized doc already
  owns the topic; if it goes deep there, remove the detail here.
- Open decisions are tracked only in `docs/questions.md`. Do not keep
  second "still open" lists in other files.
- Numeric values live only in `docs/parameters.md`.
