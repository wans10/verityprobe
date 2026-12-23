# Public reference library

`official/` is reserved for reviewed fingerprints collected directly from providers. The directory name describes the intended source. A checksum or an accepted file does not authenticate the deployment or contributor.

Use **Public export** in the local registry or `verityprobe export-public PROFILE_ID --output-dir public-review`. The regular JSON download can contain private notes, output excerpts and serving metadata. Keep it and all local history files private.

Before sharing, inspect every retained short answer and identifier. Only submit the public copy at `official/<family>/<profile_id>.json`. Follow the [contributor checklist](../CONTRIBUTING.md) to review provenance, privacy, alias ambiguity and independent replication. From the project root, run the following offline check.

```bash
uv run verityprobe audit-public fingerprints/official --json
```

The check accepts an empty directory with a blank `.gitkeep`. Zero accepted files means no public references are available. The CLI, GitHub CI and the runtime registry use the same file checks. Public entries remain separate from private user enrollments. Never submit simulation fixtures or public benchmark rows as direct references.
