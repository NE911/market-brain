"""Keep this device's Market Brain in step with the shared results on GitHub.

The daily forecasts, locked journals, self-learning and reviews are made once (GitHub Actions, or the
live-test runs) and saved in the repository's cloud/ folder. Every device that runs the engine itself
(the PC app, the phone app "On this phone") pulls that folder on start and every 30 minutes, so all of
them show the same calls and track record, while Ask, tests and charts still run locally.

Read-only: nothing is uploaded. Only github.com / raw.githubusercontent.com / api.github.com are contacted.
Files are fetched only when their git hash changed. Personal files (settings, PIN, keys, paper trades,
alerts) are never touched.
"""
from __future__ import annotations

import json
import threading
import time
import urllib.request
from pathlib import Path

# cloud/<path> -> local path (prefix match)
MAP = [
    ("cloud/latest.json", "state/latest.json"),
    ("cloud/latest_after_close.json", "state/latest_after_close.json"),
    ("cloud/learning.json", "state/learning.json"),
    ("cloud/learning_log.json", "state/learning_log.json"),
    ("cloud/journals/", "ledger_lab/"),
    ("cloud/reports/", "reports_lab/"),
    ("cloud/live/", "reports_live/"),
    ("cloud/weekly/", "state/weekly/"),
]
SKIP = ("drafts_weekend/",)
STATE = Path("state/cloud_sync.json")


def _get(url: str, timeout: int = 30) -> bytes:
    if not url.startswith(("https://api.github.com/", "https://raw.githubusercontent.com/")):
        raise ValueError("sync only reads from GitHub")
    req = urllib.request.Request(url, headers={"User-Agent": "MarketBrain-sync", "Accept": "application/vnd.github+json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def _local(path: str) -> str | None:
    if any(s in path for s in SKIP):
        return None
    for src, dst in MAP:
        if path == src:
            return dst
        if src.endswith("/") and path.startswith(src):
            return dst + path[len(src):]
    return None


def pull(repo: str, branch: str = "main") -> dict:
    """Download changed shared files. Returns {"updated": n, "files": [...]} or {"error": ...}."""
    repo = (repo or "").strip().strip("/")
    if repo.count("/") != 1 or repo.startswith("http"):
        return {"error": "no GitHub repository set (owner/repo)"}
    try:
        tree = json.loads(_get(f"https://api.github.com/repos/{repo}/git/trees/{branch}?recursive=1"))
    except Exception as e:
        return {"error": f"couldn't reach GitHub: {e}"}
    seen = json.loads(STATE.read_text()) if STATE.exists() else {}
    updated = []
    for item in tree.get("tree", []):
        if item.get("type") != "blob":
            continue
        dst = _local(item["path"])
        if not dst or seen.get(item["path"]) == item["sha"]:
            continue
        try:
            data = _get(f"https://raw.githubusercontent.com/{repo}/{branch}/{item['path']}", timeout=60)
        except Exception:
            continue
        p = Path(dst)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(p.suffix + ".part")
        tmp.write_bytes(data)
        tmp.replace(p)
        seen[item["path"]] = item["sha"]
        updated.append(dst)
    STATE.parent.mkdir(exist_ok=True)
    seen["_last"] = time.strftime("%Y-%m-%d %H:%M:%S")
    STATE.write_text(json.dumps(seen, indent=0))
    return {"updated": len(updated), "files": updated[:50], "at": seen["_last"]}


def status() -> dict:
    if not STATE.exists():
        return {"last": None}
    return {"last": json.loads(STATE.read_text()).get("_last")}


def start_background(get_repo, every_min: int = 30) -> None:
    """Pull now and then every `every_min` minutes, in a daemon thread. get_repo() returns owner/repo or ''."""
    def loop():
        while True:
            try:
                r = get_repo()
                if r:
                    print("Shared results from GitHub:", pull(r))
            except Exception as e:
                print("sync skipped:", e)
            time.sleep(every_min * 60)
    threading.Thread(target=loop, daemon=True, name="cloud-sync").start()
