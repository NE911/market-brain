"""Android start-up with over-the-air updates and automatic rollback.

ota/state.json keeps: current (last version that started fine), trying (version being tried this launch),
pending (downloaded, verified, used from the next launch), bad (versions that failed to start; never retried).
"""
import json
import os
import shutil
import sys
import threading
import time
import urllib.request
from pathlib import Path


def _load(p):
    try:
        return json.loads(p.read_text())
    except Exception:
        return {}


def _save(p, st):
    p.write_text(json.dumps(st))


def _purge_brain():
    for k in [k for k in sys.modules if k == "brain" or k.startswith("brain.")]:
        del sys.modules[k]


def main(files_dir, update_repo=""):
    ota = Path(files_dir) / "ota"
    ota.mkdir(parents=True, exist_ok=True)
    sp = ota / "state.json"
    st = _load(sp)
    st.setdefault("bad", [])
    if update_repo:
        os.environ.setdefault("MB_UPDATE_REPO", update_repo)
    # 1. a new version was tried twice and never answered -> it failed: roll back for good
    #    (one unconfirmed try is allowed: the app may simply have been closed during start-up)
    if st.get("trying"):
        st["attempts"] = st.get("attempts", 0) + 1
        if st["attempts"] >= 2:
            st["bad"].append(st.pop("trying")); st["attempts"] = 0
    # 2. a verified package is waiting -> try it this launch
    if st.get("pending") and st["pending"] not in st["bad"] and not st.get("trying"):
        st["trying"] = st.pop("pending"); st["attempts"] = 0
    _save(sp, st)
    use = st.get("trying") or st.get("current")
    if use and (ota / "versions" / use / "brain").exists():
        sys.path.insert(0, str(ota / "versions" / use))
    try:
        import brain.web.server as server
    except Exception:
        # this update cannot even be imported: mark it bad, go back to the last good update, else the built-in app
        st = _load(sp); st.setdefault("bad", [])
        if use:
            st["bad"].append(use); st.pop("trying", None); st["attempts"] = 0
            if st.get("current") == use:
                st.pop("current", None)
        _save(sp, st)
        sys.path = [p for p in sys.path if "/ota/versions/" not in p.replace("\\", "/")]
        _purge_brain()
        good = st.get("current")
        if good and (ota / "versions" / good / "brain").exists():
            sys.path.insert(0, str(ota / "versions" / good))
        try:
            import brain.web.server as server
        except Exception:
            sys.path = [p for p in sys.path if "/ota/versions/" not in p.replace("\\", "/")]
            _purge_brain()
            import brain.web.server as server
    threading.Thread(target=_confirm_then_check, args=(sp, ota), daemon=True).start()
    server.main()


def _confirm_then_check(sp, ota):
    port = os.environ.get("MB_PORT", "8790")
    for _ in range(60):                                   # wait up to ~2 min for the app to answer
        time.sleep(2)
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/status", timeout=3) as r:
                if r.status == 200:
                    break
        except Exception:
            continue
    else:
        return                                            # never came up: leave "trying" so next launch rolls back
    st = _load(sp)
    if st.get("trying"):
        st["current"] = st.pop("trying"); st["attempts"] = 0
        _save(sp, st)
    keep = {st.get("current"), st.get("pending")}
    for d in (ota / "versions").glob("*") if (ota / "versions").exists() else []:
        if d.name not in keep:
            shutil.rmtree(d, ignore_errors=True)
    try:                                                  # background: fetch the next update for the next start
        from brain import ota as OTA
        OTA.stage(ota)
    except Exception:
        pass
