# VerityProbe public visitor workbench

This directory contains the source for the public self-service verification portal.
It is separate from the single-user operator console in `src/verityprobe/web`.

The portal supports a single target, multiple models at one HTTPS origin, and one model across multiple HTTPS origins. Each target can choose the native protocol or one of the supported protocol adapters. API credentials are encrypted in the browser with a one-time server ticket and are not written to the database or sample records.

Visitors may opt in to contribute a summary. The private store keeps only the date, target hostname, claimed model, verdict, request count, usable-answer count, rejected-answer count, and error count. Records are purged after 90 days. API keys, raw replies, visitor IPs, and credentials are excluded from the contribution store.

## Local tests

From the repository root run

```bash
uv run pytest -q tests deploy/visitor/tests
```

The portal requires these runtime variables in a self-hosted deployment.

- `VP_SITE_DOMAIN` is the HTTPS hostname serving the portal.
- `VP_SITE_IPS` lists the portal server's public addresses. They are rejected as outbound targets.
- `VP_SAMPLE_DIR` points to a private directory with mode `0700`.
- `VERITYPROBE_SERVER=1` and `VERITYPROBE_OFFLINE=1` keep the portal on the bundled reference library.

Only public HTTPS DNS names on port 443 are accepted. The portal rejects the portal's own hostname, official provider domains, local and reserved address ranges, redirects, query strings, and arbitrary paths.
