"""Resume the official CoQA JSON in bounded ranges, entirely on the server data disk."""
import argparse
import concurrent.futures
import http.client
import json
import os
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from movieqa.cross_domain import validate_cross_domain_paths
from movieqa.data import read_json

URL = "https://downloads.cs.stanford.edu/nlp/data/coqa/coqa-dev-v1.0.json"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="config_cross_domain.json")
    args = p.parse_args()
    data, _ = validate_cross_domain_paths(read_json(args.config))
    if os.name == "nt" or not any(p.name.startswith("data") for p in data.parents):
        raise RuntimeError("downloads_require_server_data_disk")
    raw = data / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    target = raw / "coqa-dev-v1.0.json"
    with urllib.request.urlopen(urllib.request.Request(URL, method="HEAD"), timeout=30) as response:
        total = int(response.headers["Content-Length"])
        etag = response.headers.get("ETag")
    if total != 9090845 or not etag:
        raise ValueError("unexpected_official_coqa_metadata")
    directory = raw / "coqa_parts"
    directory.mkdir(exist_ok=True)
    size = 512 * 1024
    ranges = [(start, min(start + size, total) - 1) for start in range(0, total, size)]

    def one(bounds):
        start, end = bounds
        dest = directory / (str(start) + ".part")
        if dest.exists() and dest.stat().st_size == end - start + 1:
            return dest
        request = urllib.request.Request(URL, headers={"Range": f"bytes={start}-{end}",
                     "Accept-Encoding": "identity", "If-Match": etag})
        for attempt in range(5):
            try:
                with urllib.request.urlopen(request, timeout=60) as response:
                    if response.status != 206 or response.headers.get("Content-Range") != f"bytes {start}-{end}/{total}" or response.headers.get("ETag") != etag:
                        raise ValueError("range_response_mismatch")
                    payload = response.read()
                break
            except (urllib.error.URLError, TimeoutError, OSError, http.client.IncompleteRead):
                if attempt == 4:
                    raise
                time.sleep(min(2 ** (attempt + 1), 10))
        if len(payload) != end - start + 1:
            raise ValueError("incomplete_source_range")
        temp = dest.with_suffix(".tmp")
        temp.write_bytes(payload)
        temp.replace(dest)
        return dest

    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(one, bounds) for bounds in ranges]
        for i, future in enumerate(concurrent.futures.as_completed(futures), 1):
            future.result()
            print(json.dumps({"completed_parts": i, "total_parts": len(ranges)}), flush=True)
    body = b"".join((directory / (str(start) + ".part")).read_bytes() for start, _ in ranges)
    assert len(body) == total
    source = json.loads(body)
    assert len(source["data"]) == 500 and source["version"] == "1.0"
    temp = target.with_suffix(".tmp")
    temp.write_bytes(body)
    temp.replace(target)
    for start, _ in ranges:
        (directory / (str(start) + ".part")).unlink()
    directory.rmdir()
    print(json.dumps({"complete": True, "bytes": total, "source": URL}), flush=True)


if __name__ == "__main__":
    main()
