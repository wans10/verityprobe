"""Private site-owner statistics. No HTTP access. One append-only UTC+8 day per file."""

import asyncio
import json
import os
import re
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

from relay import supported

DAYFILE = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}\.jsonl")
ZONE = timezone(timedelta(hours=8))


def today():
    return datetime.now(ZONE).date()


class Samples:
    def __init__(self, root):
        self.root = Path(root)
        if not self.root.is_dir() or self.root.is_symlink() or self.root.stat().st_mode & 0o077:
            raise ValueError("Require private sample directory")

    def purge(self):
        cutoff = today() - timedelta(days=90)
        for file in self.root.iterdir():
            if (
                DAYFILE.fullmatch(file.name)
                and not file.is_symlink()
                and date.fromisoformat(file.stem) <= cutoff
            ):
                file.unlink(missing_ok=True)

    async def maintain(self):
        while True:
            try:
                self.purge()
            except OSError:
                print("Private retention check failed", flush=True)
            await asyncio.sleep(60)

    def append(self, host, model, result, models, labels):
        if (
            not supported(host)
            or model not in models
            or result.get("verdict") not in labels
            or "error" in result
        ):
            return False
        counts = {k: result.get(k) for k in ("requests", "answers", "rejected", "errors")}
        if any(
            v is not None and (type(v) is not int or not 0 <= v <= 204) for v in counts.values()
        ):
            return False
        if not counts["requests"]:
            return False
        self.purge()
        day = today().isoformat()
        row = {
            "date": day,
            "domain": host,
            "model": model,
            "verdict": result["verdict"],
            **counts,
        }
        line = (json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n").encode()
        fd = os.open(
            self.root / (day + ".jsonl"),
            os.O_APPEND | os.O_CREAT | os.O_WRONLY | os.O_NOFOLLOW,
            0o600,
        )
        try:
            if os.write(fd, line) != len(line):
                raise OSError("short write")
            os.fsync(fd)
        finally:
            os.close(fd)
        return True
