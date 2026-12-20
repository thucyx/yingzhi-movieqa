"""Freeze the supplementary inference source without changing MovieQA snapshots."""
import hashlib
import io
import json
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    names = list((ROOT / "movieqa").glob("*.py")) + list((ROOT / "tests").glob("*.py"))
    names += [ROOT / "tools" / name for name in (
        "prepare_cross_domain.py", "evaluate_cross_domain.py", "configure_cross_domain.py",
        "run_cross_domain.py", "build_official_index.py", "prepare_official.py")]
    data = {p.relative_to(ROOT).as_posix(): p.read_bytes() for p in sorted(names)}
    stream = io.BytesIO()
    with zipfile.ZipFile(stream, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, content in data.items():
            info = zipfile.ZipInfo(name, date_time=(2026, 12, 13, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            archive.writestr(info, content)
    payload = stream.getvalue()
    manifest = {"protocol": "cross-domain-v1", "archive": "cross-domain-v1-source.zip",
                "sha256": hashlib.sha256(payload).hexdigest(),
                "files": {name: hashlib.sha256(content).hexdigest() for name, content in data.items()}}
    directory = ROOT / "reproduce"
    directory.mkdir(exist_ok=True)
    target = directory / "FROZEN_CROSS_DOMAIN_SOURCE.json"
    if target.exists() and json.loads(target.read_text(encoding="utf-8")) != manifest:
        raise RuntimeError("existing_cross_domain_freeze_differs_do_not_overwrite")
    (directory / manifest["archive"]).write_bytes(payload)
    target.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"sha256": manifest["sha256"], "files": len(data)}))


if __name__ == "__main__":
    main()
