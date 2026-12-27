"""Run a disposable, network-isolated Docker Compose check. Requires Compose 2.24.4+."""

import json
import os
import subprocess
import tempfile
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# Read the generated login password only inside the container. Never print or pass
# credentials to a host command. The network namespace has only loopback.
CHECK = r"""
from pathlib import Path
import base64, http.client, json, os, sys
from verityprobe import __version__
from verityprobe.web.app import STATIC_DIR
home = Path.home() / '.verityprobe'
pw = home / 'web-password'
assert os.getuid() != 0 and (pw.stat().st_mode & 0o777) == 0o600
assert not (home/'keys.json').exists()
secret = pw.read_bytes().strip()
assert len(secret) >= 32
auth = "Basic " + base64.b64encode(b"admin:" + secret).decode("ascii")

def api(path, code=200, body=None, authenticated=True):
    conn = http.client.HTTPConnection("127.0.0.1",8765, timeout=30)
    headers={"Content-Type":"application/json"}
    if authenticated:
        headers["Authorization"]=auth
    conn.request("GET" if body is None else "POST",path,
                 None if body is None else json.dumps(body),headers)
    resp=conn.getresponse()
    data=resp.read()
    conn.close()
    assert resp.status==code,(path,resp.status)
    assert secret not in data
    return data

health = json.loads(api('/api/health',authenticated=False))
assert health['status']=='ok' and health['version']==__version__
api('/',401,authenticated=False)
api('/api/history',401,authenticated=False)
api('/api/library',401,authenticated=False)
api('/api/library/update',401,{},authenticated=False)
assert b'workbench.js' in api('/') and b'targets.js' in api('/')
for name in ('app.js','targets.js','workbench.js','styles.css','workbench.css','favicon.svg'):
    assert api('/static/'+name)==(STATIC_DIR/name).read_bytes()
assert json.loads(api('/api/presets'))['server'] is True
def library(action,version,count):
    data=json.loads(api("/api/library"+action,body={} if action else None))
    assert (data["version"],data["count"],data["error"])==(version,count,"")
    assert data["offline"] and not data["automatic"]
    profiles=json.loads(api("/api/profiles"))["profiles"]
    assert sum(p["distributed"] for p in profiles)==count
    if version==3:
        assert sum(p["distributed"] and p["health"]["usable"] for p in profiles)==12

if sys.argv[1]=='first':
    library("",3,12)
    library("/rollback",2,6)
else:
    library("",2,6)
    library("/rollback",1,6)
    library("/unpin",3,12)
assert json.loads(api("/api/library/update",409,{}))["detail"]=="offline"
api('/api/keys',403,{'keys':{}})
api('/api/jobs/identify',400,{'target_base_url':'https://unlisted.example','target_model':'x','target_api_key':''})
assert not (home/'keys.json').exists()
if sys.argv[1]=='first':
    assert not json.loads(api('/api/history'))['items']
    demo=json.loads(api('/api/demo',body={'depth':'quick','scenario':'genuine_gpt'}))
    assert demo['report']['mode']=='demo'
    (home/'check-id').write_text(demo['report']['report_id'])
    (home/'check-inode').write_text(str(pw.stat().st_ino))
else:
    assert (home/'check-inode').read_text()==str(pw.stat().st_ino)
    report=(home/'check-id').read_text()
    items=json.loads(api('/api/history'))['items']
    assert len(items)==1 and items[0]['report_id']==report
    assert json.loads(api('/api/history/'+report+'/export?format=json'))['report_id']==report
print("Passed isolated container checks:",sys.argv[1])
"""


def main() -> None:
    name = "vpsmoke" + uuid.uuid4().hex[:12]
    env = {
        **os.environ,
        "VERITYPROBE_OFFLINE": "1",
        "VERITYPROBE_RELAY_HOSTS": "",
        "VERITYPROBE_PORT": "8765",
    }
    with tempfile.TemporaryDirectory() as directory:
        override = Path(directory) / "smoke.yaml"
        override.write_text(
            "services:\n  verityprobe:\n    network_mode: none\n"
            "    ports: !reset []\n    restart: 'no'\n"
        )
        base = ["docker", "compose", "--project-name", name, "-f", str(ROOT / "compose.yaml")]

        def command(args: list[str], capture: bool = False) -> str:
            result = subprocess.run(
                args,
                cwd=ROOT,
                env=env,
                check=True,
                text=True,
                stdout=subprocess.PIPE if capture else None,
            )
            return result.stdout or ""

        def config(args: list[str]) -> dict:
            return json.loads(command([*args, "config", "--format", "json"], True))["services"][
                "verityprobe"
            ]

        service = config(base)
        assert len(service["ports"]) == 1 and service["ports"][0]["host_ip"] == "127.0.0.1"
        isolated = [*base, "-f", str(override)]
        cfg = config(isolated)
        assert cfg["network_mode"] == "none" and not cfg.get("ports")
        assert cfg["read_only"] and "ALL" in cfg["cap_drop"]
        assert len(cfg["volumes"]) == 1 and cfg["volumes"][0]["source"] == "data"
        try:
            command([*isolated, "build", "verityprobe"])
            for phase in ("first", "recreated"):
                command(
                    [
                        *isolated,
                        "up",
                        "--no-build",
                        "--force-recreate",
                        "--wait",
                        "--wait-timeout",
                        "90",
                    ]
                )
                command([*isolated, "exec", "-T", "verityprobe", "python", "-c", CHECK, phase])
        finally:
            # The unique project owns only its test volume and auto-named local image.
            command([*isolated, "down", "--volumes", "--rmi", "local"])


if __name__ == "__main__":
    main()
