import json
import os
import re
import shutil
import subprocess
import time
from pathlib import Path

REPO = "dung11122d/cloud-video-studio"
RELEASE = "parade-4k60-ready"
RCLONE = r"D:\Antigravity\tools\rclone\rclone.exe"
CURL = r"C:\Windows\System32\curl.exe"
WORK_DIR = Path(r"D:\Antigravity\cloud-video-studio\_relay_tmp")


def list_drive_files(folder_id: str) -> dict[str, int]:
    p = subprocess.run(
        [RCLONE, "lsjson", f"gdrive_new,root_folder_id={folder_id}:", "--include", "*.mp4"],
        capture_output=True, text=True
    )
    if p.returncode != 0 or not p.stdout.strip():
        return {}
    return {it.get("Name", ""): int(it.get("Size", 0)) for it in json.loads(p.stdout)}


def download_asset_http1(asset_name: str, dest: Path):
    url = f"https://github.com/{REPO}/releases/download/{RELEASE}/{asset_name}"
    cmd = [
        CURL, "--http1.1", "-fSL", "-C", "-",
        "--retry", "6", "--retry-delay", "5",
        "--connect-timeout", "30",
        "-o", str(dest), url
    ]
    subprocess.run(cmd, check=True)


def relay_one():
    p = subprocess.run(
        ["gh", "release", "view", RELEASE, "-R", REPO, "--json", "assets", "-q", "[.assets[].name]"],
        capture_output=True, text=True
    )
    if p.returncode != 0:
        return False
    assets = sorted(json.loads(p.stdout))
    metas = [a for a in assets if re.match(r"l(?:67|8)_ready_(\d+)__meta\.json$", a)]
    if not metas:
        return False

    WORK_DIR.mkdir(parents=True, exist_ok=True)
    drive_cache: dict[str, dict[str, int]] = {}

    for meta_name in metas:
        prefix = meta_name.replace("meta.json", "")
        meta_path = WORK_DIR / meta_name
        download_asset_http1(meta_name, meta_path)
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        mp4_name = meta["mp4_name"]
        mp4_size = int(meta["mp4_size"])
        folder_id = meta["target_folder_id"]

        if folder_id not in drive_cache:
            drive_cache[folder_id] = list_drive_files(folder_id)

        existing_sz = drive_cache[folder_id].get(mp4_name, 0)
        if existing_sz > 500_000_000:
            print(f"[SKIP] {mp4_name} already on Drive ({existing_sz/(1024**3):.2f} GiB)! Purging release staging assets...", flush=True)
            for a in [x for x in assets if x.startswith(prefix)]:
                subprocess.run(["gh", "release", "delete-asset", RELEASE, a, "-R", REPO, "-y"], capture_output=True)
            meta_path.unlink(missing_ok=True)
            continue

        missing = [pt for pt in meta["parts"] if pt not in assets]
        if missing:
            print(f"[WAIT] {mp4_name} still missing parts: {missing}", flush=True)
            meta_path.unlink(missing_ok=True)
            continue

        job_dir = WORK_DIR / f"job_{meta['idx']:02d}"
        if job_dir.exists():
            shutil.rmtree(job_dir, ignore_errors=True)
        job_dir.mkdir(parents=True, exist_ok=True)

        try:
            print(f"[RELAY] Downloading {len(meta['parts'])} parts via HTTP/1.1 resume for {mp4_name}...", flush=True)
            for asset_n in [x for x in assets if x.startswith(prefix) and x != meta_name]:
                download_asset_http1(asset_n, job_dir / asset_n)

            merged = job_dir / mp4_name
            with merged.open("wb") as out_f:
                for pt in meta["parts"]:
                    pt_p = job_dir / pt
                    with pt_p.open("rb") as in_f:
                        shutil.copyfileobj(in_f, out_f, length=16 * 1024 * 1024)
                    pt_p.unlink(missing_ok=True)

            actual_sz = merged.stat().st_size
            if actual_sz != mp4_size:
                raise RuntimeError(f"Merged size mismatch: {actual_sz} != {mp4_size}")

            qa_src = job_dir / f"{prefix}qa.json"
            seo_src = job_dir / f"{prefix}seo.json"
            if qa_src.exists():
                qa_src.rename(job_dir / meta["qa_name"])
            if seo_src.exists():
                seo_src.rename(job_dir / meta["seo_name"])

            print(f"[RELAY] Uploading {mp4_name} ({actual_sz/(1024**3):.2f} GiB) to Drive ({meta['subfolder']})...", flush=True)
            subprocess.run([
                RCLONE, "copyto", str(merged), f"gdrive_new,root_folder_id={folder_id}:{mp4_name}",
                "--drive-chunk-size", "128M", "--retries", "8", "--retries-sleep", "20s", "-v"
            ], check=True)
            for jname in (meta.get("qa_name"), meta.get("seo_name")):
                if jname and (job_dir / jname).exists():
                    subprocess.run([
                        RCLONE, "copyto", str(job_dir / jname), f"gdrive_new,root_folder_id={folder_id}:{jname}",
                        "--ignore-existing"
                    ], check=False)

            after = list_drive_files(folder_id)
            if after.get(mp4_name, 0) == mp4_size:
                print(f"[DONE] Verified {mp4_name} on hamaviedu05! Purging release staging assets...", flush=True)
                for a in [x for x in assets if x.startswith(prefix)]:
                    subprocess.run(["gh", "release", "delete-asset", RELEASE, a, "-R", REPO, "-y"], capture_output=True)
            else:
                raise RuntimeError(f"Post-upload verification failed for {mp4_name}")
        finally:
            shutil.rmtree(job_dir, ignore_errors=True)
            meta_path.unlink(missing_ok=True)
        return True
    return False


if __name__ == "__main__":
    print("Relay worker v2 started (HTTP/1.1 curl + auto-dedup staging -> hamaviedu05@gmail.com)...", flush=True)
    while True:
        try:
            did_work = relay_one()
            if not did_work:
                time.sleep(45)
        except Exception as exc:
            print(f"[ERR] {exc}", flush=True)
            time.sleep(30)
