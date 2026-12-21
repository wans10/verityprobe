# Official Fingerprint Registry

This directory stores **verified, real-API** fingerprint profiles submitted via Pull Request or enrolled directly with official provider API keys.

- **No synthetic or fabricated fingerprints are ever stored in `official/`.**
- Fingerprint JSON files contain **only** statistical token distributions, differential tokenizer deltas, stylometry metrics, and protocol metadata (plus a `content_sha256` checksum). They **never** contain API keys.
- When you enroll a model locally via the Web UI or `verityprobe enroll`, it is saved to `~/.verityprobe/fingerprints/`. You can export it and submit it here as a PR to help the open-source community!

See [CONTRIBUTING.md](../CONTRIBUTING.md) for the full submission checklist.
