"""Read a file from Google Drive without mounting it (standard library only).

The access token comes from BENCH_DRIVE_TOKEN, or from `gcloud auth login --enable-gdrive-access` on this machine.
"""
import json
import os
import shutil
import subprocess
import time
from urllib.error import HTTPError
from urllib.parse import quote, urlencode
from urllib.request import Request, urlopen

API = "https://www.googleapis.com/drive/v3/files"


def token():
    given = os.environ.get("BENCH_DRIVE_TOKEN")
    if given:
        return given
    if not shutil.which("gcloud"):
        raise ValueError("no way to read Drive: set BENCH_DRIVE_TOKEN, or install gcloud and sign in with "
                         "`gcloud auth login --enable-gdrive-access`; or pass the files with --packages FOLDER")
    r = subprocess.run(["gcloud", "auth", "print-access-token"], capture_output=True, text=True)
    if r.returncode:
        raise ValueError("gcloud is not signed in: run `gcloud auth login --enable-gdrive-access`")
    return r.stdout.strip()


def get(url, key, tries=6):
    for n in range(tries):
        try:
            return urlopen(Request(url, headers={"Authorization": f"Bearer {key}"}), timeout=120)
        except HTTPError as exc:
            busy = exc.code == 429 or exc.code >= 500 or b"ateLimit" in exc.read()  # rateLimitExceeded comes as a 403
            if busy and n < tries - 1:
                time.sleep(2 ** n)
                continue
            why = "" if busy else "; the sign-in is missing or has no Drive access" if exc.code in {401, 403} else ""
            raise ValueError(f"Drive answered HTTP {exc.code}{why}") from None


def download(name, sha256, dest):
    """Save the file with this name and content to dest. Older files of the same name are left alone."""
    key, escaped = token(), name.replace("\\", "\\\\").replace("'", "\\'")
    query = urlencode({"q": f"name = '{escaped}' and trashed = false", "fields": "files(id,sha256Checksum)", "pageSize": 100,
                       "supportsAllDrives": "true", "includeItemsFromAllDrives": "true"})
    with get(f"{API}?{query}", key) as r:
        files = json.load(r)["files"]
    found = next((f["id"] for f in files if f.get("sha256Checksum") == sha256), None)
    if not found:
        raise ValueError(f"{name}: " + ("the copy on Drive is another version than this experiment uses" if files else
                                        "not found on the signed-in Drive (has it been shared with this account?)"))
    with get(f"{API}/{quote(found)}?alt=media&supportsAllDrives=true", key) as r, open(dest, "wb") as f:
        shutil.copyfileobj(r, f, 1 << 20)
