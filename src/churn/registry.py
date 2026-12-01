
"""A tiny model registry: numbered versions, a checksum for each, and a pointer to the version in use."""
import hashlib
import json
import platform
import time
from pathlib import Path

import joblib
import sklearn
import xgboost


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(65536), b""):
            h.update(block)
    return h.hexdigest()


def list_versions(root):
    root = Path(root)
    if not root.exists():
        return []
    names = [p.name for p in root.iterdir() if p.is_dir() and p.name[0] == "v" and p.name[1:].isdigit()]
    return sorted(names, key=lambda n: int(n[1:]))


def register(root, bundle, metrics, notes=""):
    root = Path(root)
    version = f"v{len(list_versions(root)) + 1}"
    folder = root / version
    folder.mkdir(parents=True)
    joblib.dump(bundle, folder / "model.joblib")
    meta = {
        "version": version,
        "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "sha256": sha256(folder / "model.joblib"),
        "threshold": bundle["threshold"],
        "metrics": metrics,
        "notes": notes,
        "python": platform.python_version(),
        "sklearn": sklearn.__version__,
        "xgboost": xgboost.__version__,
    }
    (folder / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    if not (root / "CURRENT").exists():
        promote(root, version)
    return version



def promote(root, version):
    root = Path(root)
    if version not in list_versions(root):
        raise ValueError(f"unknown version {version}")
    (root / "CURRENT").write_text(version, encoding="utf-8")


def current_version(root):
    pointer = Path(root) / "CURRENT"
    if not pointer.exists():
        raise FileNotFoundError(f"no model registered in {root}")
    return pointer.read_text(encoding="utf-8").strip()


def load(root, version=None):
    version = version or current_version(root)
    folder = Path(root) / version
    meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
    if sha256(folder / "model.joblib") != meta["sha256"]:
        raise ValueError(f"{version}: model file does not match its checksum")
    return joblib.load(folder / "model.joblib"), meta


def env_warnings(meta):
    running = {"sklearn": sklearn.__version__, "xgboost": xgboost.__version__}
    return [f"{k}: trained with {meta.get(k)}, running {v}" for k, v in running.items() if meta.get(k) != v]
