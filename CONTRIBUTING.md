# Contributing Official Fingerprints to VerityProbe

Community-verified official fingerprints are what power Stage 2 (Family ID) and Stage 3 (Exact Model ID) detection.

## How to submit an official model fingerprint

1. Obtain an **official, direct** API key from the model provider (do **not** collect baselines through a third-party relay!).
2. Run enrollment with `standard` or `deep` depth:
   ```bash
   uv run verityprobe enroll --provider deepseek --model deepseek-chat --depth deep
   ```
   Or enroll using the **官Key指纹采集** tab in the Web UI and click **导出 JSON**.
3. Double-check the JSON file contains:
   - Accurate `family` and `model_id`
   - `self_jsd_baseline` computed
   - `content_sha256` checksum
   - **Zero API keys or personal identifiers**
4. Place the file under `fingerprints/official/<family>/<profile_id>.json` and open a Pull Request!

## Running tests locally

```bash
uv sync --extra dev
uv run ruff check src tests
uv run pytest -v
```

Only submit the reviewed active JSON file. Local `.versions/` directories contain prior samples and are private. Check the declared depth, coverage, collection date and sampling settings before submission.
