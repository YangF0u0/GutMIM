"""Portable model files and content validation."""
import hashlib
import json
import math
from pathlib import Path, PurePosixPath, PureWindowsPath

REQUIRED_FILES = {"config.json", "processing.json", "model.pt", "assets/pool.json",
                  "assets/nodes.json", "assets/vocabulary.json", "assets/taxonomy.pt",
                  "assets/cooccurrence.pt"}

def relative_file(root, name):
    if not isinstance(name, str) or not name or "\\" in name:
        raise ValueError("artifact paths must be nonempty relative POSIX paths")
    part = PurePosixPath(name)
    if part.is_absolute() or PureWindowsPath(name).drive or ".." in part.parts:
        raise ValueError("artifact path must stay inside the model directory")
    root = Path(root).resolve()
    path = (root / part).resolve()
    if not path.is_relative_to(root) or not path.is_file():
        raise ValueError("artifact file is missing or escapes the model directory")
    return path

def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()

def read_json(path):
    value = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError("expected a JSON object")
    return value

def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")

def validate_processing(value):
    if set(value) != {"max_length", "clr_epsilon", "taxonomy_source", "aliases"}:
        raise ValueError("processing configuration has unsupported or missing fields")
    length = value["max_length"]
    if isinstance(length, bool) or not isinstance(length, int) or length < 1:
        raise ValueError("max_length must be a positive integer")
    eps = value["clr_epsilon"]
    if isinstance(eps, bool) or not isinstance(eps, (int, float)) or not math.isfinite(eps) or not 0 < eps < 1:
        raise ValueError("clr_epsilon must be finite and between zero and one")
    if value["taxonomy_source"] not in {"SILVA", "HMC"} or not isinstance(value["aliases"], dict):
        raise ValueError("unsupported taxonomy processing configuration")
    return value

def validate_bundle(directory):
    root = Path(directory).expanduser().resolve()
    manifest = read_json(relative_file(root, "manifest.json"))
    if manifest.get("schema") != "gutmim.inference_bundle":
        raise ValueError("unsupported inference bundle")
    records = manifest.get("files")
    if not isinstance(records, dict) or set(records) != REQUIRED_FILES:
        raise ValueError("model bundle must list exactly the required inference files")
    for name, expected in records.items():
        if not isinstance(expected, str) or sha256(relative_file(root, name)) != expected:
            raise ValueError("model bundle content hash mismatch: " + name)
    validate_processing(read_json(root / "processing.json"))
    return root, manifest
