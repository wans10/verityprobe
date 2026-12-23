# Contributing reference fingerprints to VerityProbe

A mislabeled reference can mislead other users. Only propose data you collected directly through an authorized provider account and have permission to share. Never submit relay captures, simulations, third-party benchmark rows or private deployment names as provider baselines.

## Generate a public copy

1. Collect a standard or deep fingerprint using the provider's direct endpoint. Use a stable, publicly identifiable model ID where possible. Keep credentials on your own machine.
2. In the registry select **Public export**, or use the commands below. The regular JSON export, the local key store, batch checkpoints and `.versions/` backups are private.
3. Inspect the result **before pushing any commits**. GitHub checks run only after the upload. Check the model ID, timestamp, short-answer histogram keys and counts, including names and other identifying strings. If any sensitive content remains, do not submit the file. Review errors locally without posting raw data.
4. Place only the reviewed JSON under `fingerprints/official/<family>/<profile_id>.json`. Run the audit again on the whole library, then open a pull request.

```bash
uv run verityprobe list
uv run verityprobe export-public "$PROFILE_ID" --output-dir public-review
uv run verityprobe audit-public public-review --json
uv run verityprobe audit-public fingerprints/official --json
```

The exporter refuses to overwrite a file. It removes free-text notes, custom display names, answer excerpts, diagnostic strings, response identifiers, latency and backend fingerprints. It retains the model ID, date, sampling settings, short-answer distributions, differential token counts, numeric style features, task outcomes and a few protocol flags. It recomputes the split-half baseline in a fixed order and the content checksum. The exported source remains `user` until read from the reviewed public registry.

## Review a contribution

- Document the provider, exact model ID, direct API protocol, collection time and depth. Never include a key or account identifier. Explain aliases, variable token counts, unusual exclusions and missing usage.
- Independently repeat collection where possible. Resolve inconsistent labels, near-duplicate distributions or unexpected changes before merging. If provenance cannot be established, keep the file out of the public library.
- Review `review_age` and `review_alias` warnings manually. A catalog omission or response alias alone cannot establish a substitution.
- The audit checks structure, checksum, label consistency, prompt coverage, count integrity, known secret patterns and allowed public fields. Files with conflicting labels, duplicate profile IDs or identical short-answer histograms are set aside together. Resolve flagged duplicates even if benign.
- Errors use sorted file numbers to avoid echoing data and filenames in build logs. Audit a single family directory inside a clean staging root to isolate a failing file. A successful check cannot detect all fabricated data, unknown secrets or misleading labels. The report always sets `provenance_verified` to false.

## Run tests locally

```bash
uv sync --extra dev
uv run ruff check src tests benchmarks
uv run pytest -q
```
