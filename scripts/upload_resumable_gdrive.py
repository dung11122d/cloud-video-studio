import configparser
import http.client
import json
import os
import subprocess
import sys
import time
import urllib.parse
from pathlib import Path

CHUNK_SIZE = 256 * 1024 * 1024  # 256 MiB chunks = ~28 requests per 7 GiB file
UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"


def get_fresh_token() -> str:
    subprocess.run(["rclone", "about", "gdrive:", "--json"], check=False, capture_output=True)
    conf_path = Path.home() / ".config" / "rclone" / "rclone.conf"
    cp = configparser.ConfigParser(interpolation=None)
    cp.read(conf_path, encoding="utf-8")
    tok_json = cp["gdrive"]["token"]
    return json.loads(tok_json)["access_token"]


def resumable_upload(local_path: Path, folder_id: str, mime_type: str = "video/mp4") -> bool:
    total = local_path.stat().st_size
    tok = get_fresh_token()

    meta = json.dumps({"name": local_path.name, "parents": [folder_id]}).encode("utf-8")
    conn = http.client.HTTPSConnection("www.googleapis.com", timeout=120)
    conn.request(
        "POST",
        "/upload/drive/v3/files?uploadType=resumable&supportsAllDrives=true",
        body=meta,
        headers={
            "Authorization": f"Bearer {tok}",
            "Content-Type": "application/json; charset=UTF-8",
            "X-Upload-Content-Type": mime_type,
            "X-Upload-Content-Length": str(total),
            "User-Agent": UA,
        },
    )
    resp = conn.getresponse()
    resp_body = resp.read().decode("utf-8", errors="replace")
    if resp.status not in (200, 201):
        print(f"[WARN] Init resumable session HTTP {resp.status}: {resp_body[:300]}", flush=True)
        return False
    session_uri = resp.getheader("Location")
    conn.close()
    if not session_uri:
        print("[WARN] No Location header returned from resumable init.", flush=True)
        return False

    parsed = urllib.parse.urlparse(session_uri)
    path_q = parsed.path + ("?" + parsed.query if parsed.query else "")

    offset = 0
    retries_left = 3
    with local_path.open("rb") as fh:
        while offset < total:
            end = min(total, offset + CHUNK_SIZE) - 1
            length = end - offset + 1
            fh.seek(offset)
            chunk = fh.read(length)

            try:
                c = http.client.HTTPSConnection(parsed.netloc, timeout=180)
                c.request(
                    "PUT",
                    path_q,
                    body=chunk,
                    headers={
                        "Authorization": f"Bearer {tok}",
                        "Content-Length": str(length),
                        "Content-Range": f"bytes {offset}-{end}/{total}",
                        "User-Agent": UA,
                    },
                )
                r = c.getresponse()
                body = r.read().decode("utf-8", errors="replace")
                status = r.status
                rng = r.getheader("Range")
                c.close()
            except Exception as exc:
                print(f"[WARN] Chunk upload exception at offset={offset}: {exc}", flush=True)
                status = 503
                body = str(exc)
                rng = None

            if status in (200, 201):
                print(f"   Uploaded 100% ({total/(1024**3):.2f} GiB) cleanly!", flush=True)
                return True
            if status == 308:
                if rng and "-" in rng:
                    offset = int(rng.split("-")[-1]) + 1
                else:
                    offset = end + 1
                print(f"   Progress: {offset*100/total:.1f}% ({offset/(1024**3):.2f}/{total/(1024**3):.2f} GiB)", flush=True)
                continue

            if status == 401:
                tok = get_fresh_token()
            if retries_left <= 0:
                print(f"[WARN] Resumable upload stopped at {offset*100/total:.1f}% (HTTP {status}: {body[:200]})", flush=True)
                return False

            wait_s = 60 if status == 429 else 25
            print(f"[WARN] HTTP {status} at {offset*100/total:.1f}% - sleeping {wait_s}s and probing byte offset...", flush=True)
            retries_left -= 1
            time.sleep(wait_s)

            # Query current byte offset from Google
            try:
                tok = get_fresh_token()
                cq = http.client.HTTPSConnection(parsed.netloc, timeout=60)
                cq.request(
                    "PUT",
                    path_q,
                    body=b"",
                    headers={
                        "Authorization": f"Bearer {tok}",
                        "Content-Length": "0",
                        "Content-Range": f"bytes */{total}",
                        "User-Agent": UA,
                    },
                )
                rq = cq.getresponse()
                rq.read()
                if rq.status in (200, 201):
                    return True
                if rq.status == 308:
                    qrng = rq.getheader("Range")
                    if qrng and "-" in qrng:
                        offset = int(qrng.split("-")[-1]) + 1
                cq.close()
            except Exception:
                pass
    return True


if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("Usage: upload_resumable_gdrive.py <local_file> <folder_id>")
        sys.exit(2)
    fp = Path(sys.argv[1])
    fid = sys.argv[2]
    mime = "application/json" if fp.suffix.lower() == ".json" else "video/mp4"
    ok = resumable_upload(fp, fid, mime)
    sys.exit(0 if ok else 1)
