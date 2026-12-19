# Verify documentation and examples

Use the repository development environment and run the checks from the repository root. The default suite also discovers
these tests.

```bash
JAX_PLATFORMS=cpu MPLBACKEND=Agg uv run --locked pytest tests/test_docs_snippets.py tests/test_examples.py tests/test_lars_local_example.py
sh tests/doctor/test_lint.sh
sh tests/doctor/test_package_support.sh
```

Each public Python fence runs in page order with page-local variables in a temporary directory. Give a recipe real local
inputs and assert an observable result. A new script needs a case in [the example tests](../../tests/test_examples.py),
including its data fixture if required. The [LaRS tests](../../tests/test_lars_local_example.py) exercise archive
extraction and figure generation. Use live data and accelerators only in separate qualification runs.

Before moving a page, update inbound links and [the redirect map](../redirects.json). Keep internal instructions in this
directory and the [design specifications](../designs/SITEMAP.md) separate from the public guides. Update
[the packaged skill](../../src/xylax/.agents/skills/xylax/SKILL.md) when a non-obvious user contract changes.

For numerical compatibility claims, use the [golden test procedures](golden-tests.md).
