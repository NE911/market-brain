"""Over-the-air (OTA) updates for Market Brain.

Every push to the GitHub repository builds an update package (see .github/workflows/release.yml):
  https://github.com/<owner>/<repo>/releases/download/ota/manifest.json
  https://github.com/<owner>/<repo>/releases/download/ota/market_brain_code.zip
The manifest holds the version, the package's SHA-256 fingerprint, its size and the change notes.

- PC: Settings -> App updates -> "Update now" downloads the package, checks the fingerprint, keeps a backup
  of the current code in .ota_backup/<version>/ and replaces brain/ (your data, settings and journals are
  untouched). Restart Market Brain to use it. "Undo last update" restores the backup.
- Android (on-phone mode): the app's start-up module (mb_boot.py) downloads the package in the background,
  checks the fingerprint, and switches to it on the next start. If the new version fails to start, the
  phone goes back to the previous version by itself and remembers not to try that version again.
- Websites (GitHub Pages / Cloudflare Pages) and the iPhone app (which shows the website) update on every
  push; open pages show a "new version - reload" banner.
Only HTTPS downloads from the configured GitHub repository are accepted.
"""
from __future__ import annotations

import hashlib
import io
import json
import os
import re
import shutil
import time
import urllib.request
import zipfile
from pathlib import Path

PKG = Path(__file__).resolve().parent                 # .../brain
UA = {"User-Agent": "MarketBrain-OTA"}
REPO_RX = re.compile(r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$")
SITE_RX = re.compile(r"^https://[a-z0-9-]+(\.[a-z0-9-]+)*\.pages\.dev/?$")   # a Cloudflare Pages site also serves /ota/


def current_version() -> str:
    p = PKG / "VERSION"
    return p.read_text().strip() if p.exists() else "dev"


def _vtuple(v: str) -> tuple:
    return tuple(int(x) for x in re.findall(r"\d+", v or "")) or (0,)


def is_newer(latest: str, current: str) -> bool:
    if not latest:
        return False
    if current == "dev":
        return True
    return _vtuple(latest) > _vtuple(current)


def update_repo(settings: dict | None = None) -> str | None:
    """owner/repo of the update source: env, then settings, then the file baked into the package."""
    cands = [os.environ.get("MB_UPDATE_REPO"), (settings or {}).get("update_repo")]
    f = PKG / "UPDATE_SOURCE"
    if f.exists():
        cands.append(f.read_text().strip())
    for c in cands:
        if c and (REPO_RX.match(c.strip()) or SITE_RX.match(c.strip())):
            return c.strip().rstrip("/")
    return None


def _base(src: str) -> str:
    return (src + "/ota/") if src.startswith("https://") else f"https://github.com/{src}/releases/download/ota/"


def manifest_url(repo: str) -> str:
    return _base(repo) + "manifest.json"


def _get(url: str, timeout: float = 20.0) -> bytes:
    if not (url.startswith("https://github.com/") or url.startswith("https://objects.githubusercontent.com/")
            or re.match(r"^https://[a-z0-9.-]+\.pages\.dev/ota/", url)):
        raise ValueError("updates are only accepted from github.com or your Cloudflare Pages site")
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def fetch_manifest(repo: str, timeout: float = 10.0) -> dict:
    m = json.loads(_get(manifest_url(repo), timeout))
    for k in ("version", "code_url", "sha256"):
        if k not in m:
            raise ValueError(f"manifest is missing {k}")
    if not m["code_url"].startswith(_base(repo).rsplit("ota/", 1)[0] if repo.startswith("https://") else f"https://github.com/{repo}/"):
        raise ValueError("package URL is not in the update repository")
    return m


def check(settings: dict | None = None) -> dict:
    repo = update_repo(settings)
    cur = current_version()
    if not repo:
        return {"version": cur, "configured": False, "update_available": False,
                "note": "No update source yet: set your GitHub repository (owner/name) in Settings -> App updates."}
    try:
        m = fetch_manifest(repo)
    except Exception as e:
        return {"version": cur, "configured": True, "repo": repo, "update_available": False, "error": f"{type(e).__name__}: {e}"}
    return {"version": cur, "configured": True, "repo": repo, "latest": m["version"], "notes": m.get("notes", ""),
            "published": m.get("published"), "size": m.get("size"), "update_available": is_newer(m["version"], cur)}


def download_package(m: dict) -> bytes:
    data = _get(m["code_url"], timeout=120)
    if hashlib.sha256(data).hexdigest() != m["sha256"].lower():
        raise ValueError("fingerprint (SHA-256) does not match - update refused")
    return data


def _safe_extract(data: bytes, dest: Path) -> None:
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        for n in z.namelist():
            if n.startswith("/") or ".." in Path(n).parts:
                raise ValueError(f"unsafe path in package: {n}")
            if not n.startswith("brain/") and n not in ("requirements.txt",):
                raise ValueError(f"unexpected file in package: {n}")
        z.extractall(dest)


# ----------------------------------------------------------------------------- PC
def apply_pc(settings: dict | None = None, project_root: Path | None = None) -> dict:
    root = Path(project_root or PKG.parent)
    info = check(settings)
    if not info.get("update_available"):
        return {**info, "applied": False}
    m = fetch_manifest(info["repo"])
    data = download_package(m)
    tmp = root / ".ota_new"
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir()
    _safe_extract(data, tmp)
    if not (tmp / "brain" / "__init__.py").exists():
        raise ValueError("package has no brain/ folder")
    backup = root / ".ota_backup" / current_version()
    shutil.rmtree(backup, ignore_errors=True)
    backup.parent.mkdir(exist_ok=True)
    shutil.copytree(root / "brain", backup / "brain", ignore=shutil.ignore_patterns("__pycache__"))
    shutil.rmtree(root / "brain")
    shutil.move(str(tmp / "brain"), str(root / "brain"))
    if (tmp / "requirements.txt").exists():
        shutil.copy(tmp / "requirements.txt", root / "requirements.txt")
    shutil.rmtree(tmp, ignore_errors=True)
    return {"applied": True, "from": info["version"], "to": m["version"], "notes": m.get("notes", ""),
            "backup": str(backup), "restart": True}


def rollback_pc(project_root: Path | None = None) -> dict:
    root = Path(project_root or PKG.parent)
    b = root / ".ota_backup"
    vers = sorted((p for p in b.glob("*") if (p / "brain").exists()), key=lambda p: p.stat().st_mtime) if b.exists() else []
    if not vers:
        return {"rolled_back": False, "note": "no backup found"}
    last = vers[-1]
    shutil.rmtree(root / "brain")
    shutil.copytree(last / "brain", root / "brain")
    shutil.rmtree(last)
    return {"rolled_back": True, "to": last.name, "restart": True}


# ----------------------------------------------------------------------------- Android (staging; see mb_boot.py)
def stage(ota_root: Path, settings: dict | None = None) -> dict:
    """Download and verify the newest package into ota_root/versions/<v>/ and mark it pending."""
    ota_root = Path(ota_root)
    st_p = ota_root / "state.json"
    st = json.loads(st_p.read_text()) if st_p.exists() else {}
    info = check(settings)
    if not info.get("update_available"):
        return {**info, "staged": False}
    if info["latest"] in st.get("bad", []):
        return {**info, "staged": False, "note": "this version failed to start before; skipped"}
    m = fetch_manifest(info["repo"])
    data = download_package(m)
    dest = ota_root / "versions" / m["version"]
    shutil.rmtree(dest, ignore_errors=True)
    dest.mkdir(parents=True)
    _safe_extract(data, dest)
    st["pending"] = m["version"]
    st["staged_at"] = int(time.time())
    st_p.write_text(json.dumps(st))
    return {**info, "staged": True, "pending": m["version"]}
