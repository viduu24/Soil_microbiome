# src/results_store.py
"""
Saved-results "memory" for slow analyses.

A finished result is written to  saved_results/<page>/<key>.json.gz  where <key> is a hash of
  * every setting that affects the result,
  * a fingerprint of the data it was computed on,
  * a code-version string the page bumps whenever its model code changes.
Re-running with identical settings on identical data therefore loads the saved result instantly;
change a setting, the data, or the code and it simply runs again.

Files are plain JSON (gzip-compressed), NOT pickle, so importing a file someone else sends you
cannot execute code. Commit the saved_results/ folder to GitHub and the deployed app starts with
those results already loaded (Streamlit Cloud's own disk is wiped on reboot, so anything saved
only on the deployed app can disappear).
"""
from __future__ import annotations

import gzip
import hashlib
import io
import json
import re
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

STORE_DIR = Path(__file__).resolve().parent / "saved_results"
_KEY_RE = re.compile(r"^[0-9a-f]{16}$")
_MAX_FILE_BYTES = 50 * 1024 * 1024


# ----------------------------------------------------------------------------- keys
def fingerprint(df: pd.DataFrame) -> str:
    """Short hash of a DataFrame's contents (so a changed dataset never reuses an old result)."""
    try:
        h = pd.util.hash_pandas_object(df, index=True).to_numpy().tobytes()
        h += "|".join(map(str, df.columns)).encode()
    except Exception:
        h = f"{df.shape}|{'|'.join(map(str, df.columns))}".encode()
    return hashlib.sha1(h).hexdigest()[:12]


def make_key(page: str, cfg: dict, data_fp: str, code_version: str) -> str:
    payload = json.dumps({"page": page, "cfg": cfg, "data": data_fp, "code": code_version},
                         sort_keys=True, default=str)
    return hashlib.sha1(payload.encode()).hexdigest()[:16]


# ----------------------------------------------------------------------------- safe (de)serialisation
def _enc(o):
    if isinstance(o, pd.DataFrame):
        return {"__df__": {"columns": [str(c) for c in o.columns],
                           "index": _enc(o.index.to_numpy()),
                           "data": [[_enc(v) for v in row] for row in o.to_numpy(dtype=object)],
                           "dtypes": [str(t) for t in o.dtypes]}}
    if isinstance(o, pd.Series):
        return {"__series__": {"name": None if o.name is None else str(o.name),
                               "index": _enc(o.index.to_numpy()), "data": _enc(o.to_numpy())}}
    if isinstance(o, np.ndarray):
        return {"__nd__": [_enc(v) for v in o.tolist()], "dtype": str(o.dtype), "shape": list(o.shape)}
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, dict):
        return {"__dict__": [[_enc(k), _enc(v)] for k, v in o.items()]}
    if isinstance(o, tuple):
        return {"__tuple__": [_enc(v) for v in o]}
    if isinstance(o, (list, set)):
        return [_enc(v) for v in o]
    if isinstance(o, (str, int, float, bool)) or o is None:
        return o
    if isinstance(o, pd.Timestamp):
        return {"__ts__": o.isoformat()}
    return str(o)


def _dec(o):
    if isinstance(o, list):
        return [_dec(v) for v in o]
    if not isinstance(o, dict):
        return o
    if "__df__" in o:
        d = o["__df__"]
        data = [[_dec(v) for v in row] for row in d["data"]]
        df = pd.DataFrame(data, columns=d["columns"], index=_dec(o["__df__"]["index"]))
        for c, t in zip(d["columns"], d["dtypes"]):
            if t.startswith(("int", "float", "bool")):
                try:
                    df[c] = df[c].astype(t)
                except (ValueError, TypeError):
                    df[c] = pd.to_numeric(df[c], errors="coerce")
        return df
    if "__series__" in o:
        d = o["__series__"]
        return pd.Series(_dec(d["data"]), index=_dec(d["index"]), name=d["name"])
    if "__nd__" in o:
        arr = np.array([_dec(v) for v in o["__nd__"]])
        try:
            arr = arr.astype(o["dtype"])
        except (ValueError, TypeError):
            pass
        return arr
    if "__dict__" in o:
        return {_dec(k): _dec(v) for k, v in o["__dict__"]}
    if "__tuple__" in o:
        return tuple(_dec(v) for v in o["__tuple__"])
    if "__ts__" in o:
        return pd.Timestamp(o["__ts__"])
    return {k: _dec(v) for k, v in o.items()}


def _path(page: str, key: str) -> Path:
    return STORE_DIR / page / f"{key}.json.gz"


# ----------------------------------------------------------------------------- save / load
def save(page: str, key: str, label: str, cfg: dict, result, data_fp: str, mode: str = "single") -> bool:
    """Write a result. Returns False (and shows nothing) if the disk is read-only."""
    meta = {"key": key, "label": label or "(unnamed)", "mode": mode, "data_fp": data_fp,
            "saved_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
            "cfg": json.loads(json.dumps(cfg, default=str))}
    try:
        p = _path(page, key)
        p.parent.mkdir(parents=True, exist_ok=True)
        blob = json.dumps({"meta": meta, "result": _enc(result)}).encode("utf-8")
        tmp = p.with_suffix(".tmp")
        tmp.write_bytes(gzip.compress(blob))
        tmp.replace(p)
        return True
    except OSError:
        return False


def _read(p: Path):
    try:
        if p.stat().st_size > _MAX_FILE_BYTES:
            return None
        obj = json.loads(gzip.decompress(p.read_bytes()).decode("utf-8"))
        return {"meta": obj["meta"], "result": _dec(obj["result"])}
    except Exception:
        return None


def load(page: str, key: str):
    p = _path(page, key)
    return _read(p) if p.exists() else None


def list_saved(page: str) -> list[dict]:
    d = STORE_DIR / page
    out = []
    if d.exists():
        for p in d.glob("*.json.gz"):
            if not _KEY_RE.match(p.name[:16]):
                continue
            try:                                   # meta only; skip the heavy result decode
                obj = json.loads(gzip.decompress(p.read_bytes()).decode("utf-8"))
                m = obj["meta"]; m["size_kb"] = round(p.stat().st_size / 1024, 1)
                out.append(m)
            except Exception:
                continue
    return sorted(out, key=lambda m: m.get("saved_at", ""), reverse=True)


def delete(page: str, key: str) -> None:
    try:
        _path(page, key).unlink(missing_ok=True)
    except OSError:
        pass


def export_zip(page: str) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_STORED) as z:
        d = STORE_DIR / page
        if d.exists():
            for p in d.glob("*.json.gz"):
                z.write(p, arcname=f"{page}/{p.name}")
    return buf.getvalue()


def import_zip(page: str, data: bytes) -> int:
    """Add results from a zip made by export_zip. Only well-named, size-limited JSON files are accepted."""
    n = 0
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        for info in z.infolist():
            name = Path(info.filename).name
            if not name.endswith(".json.gz") or not _KEY_RE.match(name[:16]) or info.file_size > _MAX_FILE_BYTES:
                continue
            raw = z.read(info)
            try:
                json.loads(gzip.decompress(raw).decode("utf-8"))["meta"]
            except Exception:
                continue
            p = _path(page, name[:16]); p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(raw); n += 1
    return n


# ----------------------------------------------------------------------------- UI
def library_ui(page: str, current_fp: str, widget_prefix: str = "rs"):
    """Expander listing saved results. Returns the selected entry ({'meta','result'}) when 'Show' is pressed."""
    items = list_saved(page)
    chosen = None
    with st.expander(f"Saved results ({len(items)})"):
        if items:
            st.dataframe(pd.DataFrame([{
                "Saved": m["saved_at"], "Name": m["label"], "Type": m.get("mode", ""),
                "Data": "current" if m.get("data_fp") == current_fp else "older data",
                "KB": m.get("size_kb")} for m in items]), hide_index=True, use_container_width=True)
            names = {m["key"]: f"{m['saved_at']}  |  {m['label']}" for m in items}
            pick = st.selectbox("Saved result", list(names), format_func=names.get, key=f"{widget_prefix}_pick")
            c1, c2, _ = st.columns([1, 1, 3])
            if c1.button("Show", key=f"{widget_prefix}_show"):
                chosen = load(page, pick)
                if chosen is None:
                    st.error("That file could not be read.")
            if c2.button("Delete", key=f"{widget_prefix}_del"):
                delete(page, pick); st.rerun()
            st.caption("'older data' means the dataset has changed since this was run; it is kept for "
                       "reference but won't be reused automatically.")
        else:
            st.caption("Nothing saved yet. Results are saved automatically when a run finishes.")
        st.download_button("Download all saved results (.zip)", export_zip(page),
                           file_name=f"saved_results_{page}.zip", mime="application/zip",
                           key=f"{widget_prefix}_zip", disabled=not items)
        st.caption("To keep results permanently on the deployed app, put the downloaded files in "
                   f"`saved_results/{page}/` in your repo and push (or import the zip below on the live app "
                   "for a temporary copy).")
        up = st.file_uploader("Import saved results (.zip)", type="zip", key=f"{widget_prefix}_up")
        if up is not None and st.button("Import", key=f"{widget_prefix}_imp"):
            try:
                st.success(f"Imported {import_zip(page, up.getvalue())} result(s).")
            except zipfile.BadZipFile:
                st.error("That isn't a valid zip file.")
    return chosen
