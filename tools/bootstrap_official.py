"""Fetch upstream code and official model runtime on the server data disk only."""
import argparse, hashlib, json, os, shutil, subprocess, time, urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
COMMIT = "7d626c77b7af30b55aa3f960cde755b9549a0616"
VERSION = "v0.40.22"
FILES = ["LICENSE", "README.md", "model/readme.md", "code/requirements.txt",
         "code/kg_rag_distractor.py", "code/kg_rag_full.py",
         "code/preprocess/hotpot_extraction.py", "code/preprocess/readme.md",
         "code/util/kg_post_processor.py", "code/util/kg_response_synthesizer.py",
         "code/util/prompt_helper.py"]

def stop_check():
    if (ROOT / "artifacts/state/STOP").exists():
        raise RuntimeError("stopped_by_user")

def download(url, dest, timeout=900):
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size:
        return
    part = dest.with_name(dest.name + ".part")
    stop_check()
    subprocess.run(["curl", "-4", "--http1.1", "-fL", "--retry", "8", "--retry-all-errors", "--retry-delay", "3",
                    "--connect-timeout", "20", "--max-time", str(timeout),
                    "--continue-at", "-", "--output", str(part), url], check=True)
    part.replace(dest)

def fetch_code():
    vendor = ROOT / "vendor/KG2RAG"
    for name in FILES:
        stop_check()
        target = vendor / name
        download("https://raw.githubusercontent.com/nju-websoft/KG2RAG/" + COMMIT + "/" + name, target, 120)
    manifest = {"repository": "https://github.com/nju-websoft/KG2RAG",
                "commit": COMMIT, "files": {name: hashlib.sha256((vendor / name).read_bytes()).hexdigest() for name in FILES}}
    (vendor / "UPSTREAM.json").write_text(json.dumps(manifest, indent=2))
    print(json.dumps({"stage": "upstream_ready", "commit": COMMIT}), flush=True)

def install_ollama():
    runtime = ROOT / "runtime/ollama"
    binary = runtime / "bin/ollama"
    if not binary.is_file():
        archive = ROOT / "runtime/downloads/ollama-linux-amd64.tar.zst"
        request = urllib.request.Request("https://api.github.com/repos/ollama/ollama/releases/tags/" + VERSION, headers={"User-Agent":"MovieQA-course-project"})
        with urllib.request.urlopen(request,timeout=30) as response: release=json.load(response)
        asset=next(a for a in release['assets'] if a['name']=='ollama-linux-amd64.tar.zst')
        expected=asset.get('digest','').removeprefix('sha256:')
        if len(expected)!=64:raise RuntimeError('upstream_runtime_checksum_missing')
        for attempt in range(3):
            if archive.exists() and hashlib.file_digest(archive.open('rb'),'sha256').hexdigest()!=expected:
                archive.unlink()
                archive.with_name(archive.name+'.part').unlink(missing_ok=True)
            download(asset['browser_download_url']+'?download=1&ts='+str(time.time_ns()),archive,7200)
            with archive.open('rb') as stream: actual=hashlib.file_digest(stream,'sha256').hexdigest()
            if actual==expected:break
        else:raise RuntimeError('runtime_checksum_mismatch')
        runtime.mkdir(parents=True, exist_ok=True)
        # The upstream runtime archive is extracted only within its dedicated directory.
        names = subprocess.check_output(["tar", "--zstd", "-tf", str(archive)], text=True).splitlines()
        for name in names:
            if Path(name).is_absolute() or ".." in Path(name).parts:
                raise ValueError("unsafe_runtime_archive_path")
        subprocess.run(["tar", "--zstd", "-xf", str(archive), "-C", str(runtime)], check=True)
    env = dict(os.environ, OLLAMA_HOST="127.0.0.1:19894",
               OLLAMA_MODELS=str(ROOT / "models/ollama"), CUDA_VISIBLE_DEVICES="0",
               OLLAMA_CONTEXT_LENGTH="8192", OLLAMA_NUM_PARALLEL="4",
               OLLAMA_MAX_LOADED_MODELS="2", OLLAMA_KEEP_ALIVE="30m",
               OLLAMA_LOAD_TIMEOUT="600", OLLAMA_FLASH_ATTENTION="1",
               OLLAMA_VULKAN="false", OLLAMA_LLM_LIBRARY="cuda_v12",
               TMPDIR=str(ROOT / "runtime/tmp"))
    (ROOT / "runtime/tmp").mkdir(parents=True, exist_ok=True)
    try:
        with urllib.request.urlopen("http://127.0.0.1:19894/api/version", timeout=2) as response:
            health = json.load(response)
    except OSError:
        memory = subprocess.check_output(["nvidia-smi", "--id=0", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], text=True)
        if int(memory.strip()) > 100:
            raise RuntimeError("selected_gpu_is_occupied")
        (ROOT / "logs").mkdir(exist_ok=True)
        service_home=ROOT/'runtime/ollama_home'
        service_home.mkdir(parents=True,exist_ok=True)
        with (ROOT / "logs/ollama_official.log").open("ab") as log:
            child = subprocess.Popen(["bwrap","--bind","/","/","--bind",str(service_home),"/home/chenyuxuan","--proc","/proc","--dev-bind","/dev","/dev",str(binary), "serve"], cwd=ROOT, env=env,
                                     stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                     start_new_session=True)
        (ROOT / "runtime/ollama_process.json").write_text(json.dumps({"pid": child.pid, "executable": str(binary), "gpu": "0"}))
        for _ in range(60):
            stop_check()
            try:
                with urllib.request.urlopen("http://127.0.0.1:19894/api/version", timeout=2) as response:
                    health = json.load(response)
                break
            except OSError:
                time.sleep(1)
        else:
            raise RuntimeError("ollama_startup_timeout")
    print(json.dumps({"stage": "ollama_ready", "version": health}), flush=True)
    for model in ["llama3:8b", "mxbai-embed-large"]:
        stop_check()
        subprocess.run([str(binary), "pull", model], cwd=ROOT, env=env, check=True)
        print(json.dumps({"stage": "model_downloaded", "model": model}), flush=True)
    with urllib.request.urlopen("http://127.0.0.1:19894/api/tags", timeout=5) as response:
        metadata = json.load(response)
    (ROOT / "models/OLLAMA_MODELS.json").write_text(json.dumps(metadata, indent=2))
    print(json.dumps({"stage": "download_complete", "models": metadata}), flush=True)

if __name__ == "__main__":
    if not str(ROOT.resolve()).startswith("/data1/chenyuxuan/"):
        raise RuntimeError("This bootstrap runs on the server data disk, never on Windows")
    fetch_code()
    install_ollama()
