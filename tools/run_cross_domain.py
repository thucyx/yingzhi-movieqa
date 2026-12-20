"""Run the already-approved supplementary experiment; defaults to a plan only."""
import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from movieqa.data import read_json
from movieqa.cross_domain import PROTOCOL, validate_cross_domain_paths


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="config_cross_domain.json")
    p.add_argument("--execute", action="store_true")
    args = p.parse_args()
    config = Path(args.config).resolve()
    cfg = read_json(config)
    validate_cross_domain_paths(cfg)
    chunks = read_json(Path(cfg["index_dir"]) / "chunks.json")
    print(json.dumps({"protocol": PROTOCOL, "sample_size": 80, "records": 160,
                      "graph_calls": len(chunks), "execute": args.execute}), flush=True)
    if not args.execute:
        return
    if not cfg.get("authorization", {}).get("enabled") or not cfg.get("cross_domain_approval", {}).get("approved"):
        raise RuntimeError("run_not_authorized")
    if not 1 <= len(chunks) <= 400:
        raise ValueError("graph_cap_exceeded")
    if Path(cfg["stop_file"]).exists() or (Path(cfg["state_dir"]) / "STOP").exists():
        raise RuntimeError("stopped_by_user")
    for stage in ("embeddings", "graph"):
        print(json.dumps({"stage": stage, "status": "starting"}), flush=True)
        subprocess.run([sys.executable, str(ROOT / "tools/build_official_index.py"),
                        "--config", str(config), "--stage", stage, "--workers", "2", "--execute"], check=True)
    subprocess.run([sys.executable, str(ROOT / "tools/evaluate_cross_domain.py"),
                    "--config", str(config), "--runs-dir", cfg["runs_dir"], "--execute"], check=True)
    print("CROSS_DOMAIN_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
