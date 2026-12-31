"""Exercise fresh and recreated public visitor containers without credentials or networking."""

import argparse
import json
import os
import subprocess
import tempfile
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

CHECK = """
import http.client, json, os, sys
from datetime import timedelta
from pathlib import Path
from verityprobe import __version__
from samples import Samples, today
from summary import overview
from portal import MODELS, OUTCOMES
phase, version = sys.argv[1:]
assert version == __version__
root = Path(os.environ["VP_SAMPLE_DIR"])
assert root == Path('/records') and os.geteuid() == root.stat().st_uid == 10001
assert root.stat().st_mode & 0o777 == 0o700
assert os.environ['VP_SITE_DOMAIN'] == 'check.example.org'
assert os.environ['VP_SITE_IPS'] == '192.0.2.1'
assert set(p.name for p in Path('/app').glob('*.py')) == {
    'portal.py','relay.py','samples.py','summary.py','credential.py'
}

def read(path, code=200, *, body=None, same_origin=True):
    c = http.client.HTTPConnection("127.0.0.1",8765,timeout=10)
    headers = {'Host':'check.example.org','X-Forwarded-Proto':'https',
               'Content-Type':'application/json','X-Site-Client':'192.0.2.2'}
    if same_origin:
        headers['Origin'] = 'https://check.example.org'
    c.request('GET' if body is None else 'POST',path,body=body,headers=headers)
    r = c.getresponse()
    raw = r.read()
    c.close()
    assert r.status == code, (path, r.status, code)
    assert not r.getheader("Set-Cookie")
    if code == 200:
        assert 'no-store' in r.getheader("Cache-Control","")
    return raw

assert json.loads(read('/health')) == {"version":version,"status":"ok"}
options=json.loads(read('/options'))
assert options["version"] == version and options["limit"]==204
assert options["max_batch"] == 6 and options["retention_days"] == 90
assert len(options["models"]) == 12 and len(options["protocols"]) == 4
assert options["custom_https"] and "hosts" not in options
assert json.loads(read('/ticket'))['ticket'] != json.loads(read('/ticket'))['ticket']
for name in ('index.html','site.css','site.js','favicon.svg'):
    assert read('/' if name == 'index.html' else '/'+name) == (Path('/app/assets')/name).read_bytes()
for path in ('/api/keys','/api/jobs','/api/history','/records','/summary','/docs','/openapi.json'):
    read(path,404)
read('/check',403,body='{}',same_origin=False)
read('/check',400,body='{"confirm":false}')
if phase == 'fresh':
    assert not list(root.iterdir())
    result = {'requests':204,'answers':180,'errors':0,'rejected':0,'verdict':'建议复测'}
    assert Samples(root).append('relay.example.org','gpt-6-luna',result,MODELS,OUTCOMES)
    old = root/((today()-timedelta(days=91)).isoformat()+'.jsonl')
    old.write_text('{}')
else:
    files=list(root.iterdir())
    assert len(files)==1 and files[0].stat().st_mode&0o777==0o600
    assert overview(root) == [{'domain':'relay.example.org','model':'gpt-6-luna',
                               'checks':1,'outcomes':{'建议复测':1}}]
print('PASS',phase,version,'isolated visitor, 12 models, 4 protocols, private records')
"""


def main() -> None:
    if not __debug__:
        raise SystemExit("Assertions required")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--local-image", action="store_true", help="Use the already loaded release image"
    )
    parser.add_argument("--compose", type=Path, default=ROOT / "deploy/visitor/compose.yaml")
    args = parser.parse_args()
    name = "vpcheck" + uuid.uuid4().hex[:12]
    env = {**os.environ, "VP_SITE_DOMAIN": "check.example.org", "VP_SITE_IPS": "192.0.2.1"}

    def run(*cmd: str) -> str:
        return subprocess.check_output(cmd, text=True, env=env, cwd=ROOT)

    with tempfile.TemporaryDirectory() as temp:
        # Do not read a local Compose override, use real host settings or bind any source files.
        base = Path(temp) / "compose.yaml"
        base.write_bytes(args.compose.read_bytes())
        cli = ["docker", "compose", "--project-name", name, "-f", str(base)]
        original = json.loads(run(*cli, "config", "--format", "json"))["services"]["portal"]
        image = original["image"]
        version = image.split(":")[-1]
        assert image == f"verityprobe-visitor:{version}"
        assert f'__version__ = "{version}"' in (ROOT / "src/verityprobe/__init__.py").read_text()
        assert len(original["ports"]) == 1 and original["ports"][0]["host_ip"] == "127.0.0.1"
        assert original["ports"][0]["target"] == 8765
        override = Path(temp) / "isolated.yaml"
        tag = image if args.local_image else f"{name}:test"
        override.write_text(
            f"services:\n  portal:\n    image: {tag}\n    network_mode: none\n"
            "    ports: !reset []\n    restart: 'no'\n"
        )
        cli.extend(["-f", str(override)])
        cfg = json.loads(run(*cli, "config", "--format", "json"))
        service = cfg["services"]["portal"]
        assert service["network_mode"] == "none" and not service.get("ports")
        assert service["read_only"] and "ALL" in service["cap_drop"]
        assert len(service["volumes"]) == 1
        volume = service["volumes"][0]
        assert (volume["type"], volume["source"], volume["target"]) == (
            "volume",
            "records",
            "/records",
        )
        assert cfg["volumes"]["records"]["name"] == f"{name}_records"
        if not args.local_image:
            subprocess.run(
                ["docker", "build", "--target", "visitor", "-t", tag, "."], check=True, cwd=ROOT
            )
        try:
            for phase in ("fresh", "recreated"):
                run(
                    *cli,
                    "up",
                    "--no-build",
                    "--pull",
                    "never",
                    "--force-recreate",
                    "-d",
                    "--wait",
                    "--wait-timeout",
                    "90",
                    "portal",
                )
                print(
                    run(*cli, "exec", "-T", "portal", "python", "-c", CHECK, phase, version).strip()
                )
        finally:
            # Only this unique project and the temporary tag are disposable.
            run(*cli, "down", "--volumes")
            if not args.local_image:
                run("docker", "image", "rm", tag)


if __name__ == "__main__":
    main()
