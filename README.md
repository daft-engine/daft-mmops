# daft-mmops

`daft-mmops` is a multimodal data processing operator library for Daft. It is
intended for reusable text, image, audio, video, document, and cross-modal
preprocessing, enrichment, model inference, and data annotation.

The current release runs on Daft and provides:

- a growing operator catalog under `mmops.operators`;
- `@mmops.row`, `@mmops.batch`, and `@mmops.operator` for developing operators;
- Python-scalar row processing and PyArrow-native batch processing;
- stateless/stateful and synchronous/asynchronous execution;
- Daft resource, concurrency, retry, and error-policy integration.

For implementation rules and complete templates, see the
[Multimodal Operator Development Guide](docs/operator-development.md).
Repository-wide automation rules are defined in [AGENTS.md](AGENTS.md).

## Installation

Install only the released modality you need:

```bash
python -m pip install 'daft-mmops[text]'
```

Available extras:

| Extra | Purpose |
|---|---|
| `text` | Daft runtime and all released text operators |
| `image` | reserved for image operators; currently empty |
| `audio` | reserved for audio operators; currently empty |
| `video` | reserved for video operators; currently empty |
| `document` | reserved for document operators; currently empty |
| `multimodal` | reserved for cross-modal operators; currently empty |
| `all` | dependency union of `text`, `image`, `audio`, `video`, `document`, and `multimodal`; currently equivalent to `text` |
| `daft` | Daft runtime for SDK users who only define custom operators |
| `test` | dependencies needed to run pytest |
| `dev` | complete contributor toolchain: tests, formatting, build, and metadata checks |

From a source checkout, add `-e`, for example
`python -m pip install -e '.[text]'`. Python 3.10 or newer and PyArrow 12 or
newer are required. Version `0.1` targets the public Daft 0.7 UDF API.

All planned modality names are reserved as installation extras. An empty extra
does not mean that the modality is implemented; it provides a stable install
name until its first production operator adds runtime dependencies. The `all`
extra is always the flattened dependency union of all six modality extras, so
empty modalities currently contribute no dependencies.

## Quick start

Built-in operators are ordinary Daft expressions:

```python
import daft

from mmops.operators import KeywordMatcher, normalize_text

df = daft.from_pydict(
    {
        "text": ["  ROBOT navigation  ", None, "manipulation"],
    }
)

normalized = df.with_column(
    "normalized",
    normalize_text(df["text"], lowercase=True),
)
matcher = KeywordMatcher(
    ["robot", "navigation", "manipulation"],
    whole_word=True,
)
result = normalized.with_column(
    "keywords",
    matcher.match_batch(normalized["normalized"]),
)
```

Define a lightweight row operator with Python scalar types:

```python
import mmops


@mmops.row
def normalize(text: str) -> str:
    return text.strip().lower()


df = df.with_column("normalized", normalize(df["text"]))
```

Batch and stateful operators use the same expression style. See the
[development guide](docs/operator-development.md#choose-an-execution-shape) for
Arrow batch and model-backed class templates.

## Text operators

The text package contains two stateless and one stateful operators:

| Operator | State and entrypoints | Behavior | Framework contract covered |
|---|---|---|---|
| `normalize_text` | stateless batch | Unicode, lowercase, whitespace collapse, and trim options | scalar options, Arrow kernels, null and empty batches |
| `special_characters_filter` | stateless batch | special-character ratio keep mask with min/max ratio bounds | strict option validation, Arrow buffer kernel, null and empty batches |
| `KeywordMatcher` | worker-local row + batch | compiled keyword matching with case and whole-word options | constructor options, row/batch parity, Arrow list output, null and pickle |

```python
from mmops.operators.text import (
    KeywordMatcher,
    normalize_text,
    special_characters_filter,
)

df = df.with_column(
    "normalized",
    normalize_text(df["text"], lowercase=True),
)

matcher = KeywordMatcher(
    ["robot", "manipulation", "navigation"],
    case_sensitive=False,
    whole_word=True,
)
df = df.with_column("keywords", matcher.match_batch(df["normalized"]))
df = df.with_column("keep", special_characters_filter(df["text"]))
```

`normalize_text` uses Arrow compute kernels and preserves nulls.
`special_characters_filter` returns a boolean keep mask using a fixed
special-character code point set: text is kept when
`min_ratio <= special_code_points / total_code_points <= max_ratio` (defaults
`0.0` and `0.25`; empty text has ratio `0.0`) and null text yields null output.
Letters and vowel signs of living scripts are excluded from the special set.
It accepts PyArrow `string` or `large_string` arrays, rejects invalid UTF-8 in
non-null rows with `ValueError`, validates finite ratio
bounds in `[0, 1]` with `min_ratio <= max_ratio`, runs CPU-only batches of 1024
rows through the PyO3 buffer kernel when available (the aarch64 build uses a
NEON path), and uses an equivalent Python buffer reader otherwise. It
has no external model, service, credential, or GPU requirement.
`KeywordMatcher` compiles escaped regex patterns once per Daft worker/actor,
returns each configured keyword at most once in configuration order, and
returns null for null text. Keyword configuration is validated when the first
entrypoint is invoked because Daft initializes operator instances lazily.

## Current execution scope

Version 1 supports strict 1:1 Python UDF execution on Daft:

| | row | batch |
|---|---|---|
| stateless sync | supported | supported |
| stateless async | supported | supported |
| stateful sync | supported | supported |
| stateful async | supported | supported |

Batch functions accept one or more `pa.Array` inputs and return one `pa.Array`.
Use `pa.StructArray` with `unnest=True` for multiple output columns. Daft owns
planning, partitioning, local or distributed execution configured through
Daft, resource scheduling, async concurrency, retry handling, and backpressure.

Generator/flat-map UDFs, UDAFs, dynamic schemas, distributed strong state, and
execution directly through other data engines are outside version 1.

## Development

Run the formal text pipeline example:

```bash
python examples/text_pipeline.py
```

Install the contributor environment and run the test suite:

```bash
python -m pip install -e '.[dev]'
pytest -q
```

Before adding or reviewing an operator, read
[docs/operator-development.md](docs/operator-development.md) for the data
contract, state semantics, dependency policy, test matrix, and review checklist.
