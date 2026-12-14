"""Unduh bobot resmi DeQA-Doc Overall untuk pemakaian offline."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import subprocess
from urllib.parse import urlencode

REPO = "https://www.modelscope.cn/api/v1/models/zhalala/DeQA-Doc/repo"
MODEL = "deqa_0618_overall_norm_pair_1024"
ROOT = Path(__file__).resolve().parent / "models" / MODEL


def verified(path, entry):
    if not path.is_file() or path.stat().st_size != entry["Size"]:
        return False
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest() == entry["Sha256"]


def download(entry):
    target = ROOT / entry["Name"]
    if verified(target, entry):
        return
    partial = target.with_suffix(target.suffix + ".part")
    if partial.is_file() and partial.stat().st_size >= entry["Size"] and not verified(partial, entry):
        partial.replace(partial.with_suffix(".invalid"))
    if not partial.is_file() or partial.stat().st_size < entry["Size"]:
        query = urlencode({"Revision": "master", "FilePath": entry["Path"]})
        subprocess.run(
            ["curl", "-fLsS", "--retry", "3", "--connect-timeout", "20",
             "-C", "-", "-o", str(partial), f"{REPO}?{query}"],
            check=True,
        )
    if not verified(partial, entry):
        raise ValueError(f"Ukuran atau SHA-256 berbeda: {partial}")
    partial.replace(target)
    print("Terverifikasi:", target, flush=True)


def main():
    manifest = subprocess.check_output(
        ["curl", "-fLsS", "--retry", "2", "--max-time", "20", f"{REPO}/files?Recursive=true"]
    )
    entries = [
        f for f in json.loads(manifest)["Data"]["Files"]
        if f["Path"].startswith(f"{MODEL}/") and f["Name"].startswith(("config.json", "pytorch_model"))
    ]
    if len(entries) != 6:
        raise ValueError("Manifest belum berisi enam berkas checkpoint yang diharapkan.")
    ROOT.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(download, entries))


if __name__ == "__main__":
    main()
