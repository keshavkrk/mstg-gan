"""Explicit, digest-pinned model installation. Existing mismatches are never overwritten."""

import http.client
import shutil
import tempfile
import time
import urllib.request
import zipfile
from pathlib import Path

import py7zr

from .data import digest
from .features import FILES, resources

SHA = {
    "pose": "dcbb9e9dad569fff7a846263a77324fc34978fea2bfb039c012d710e1776ae44",
    "identity": "ea0d488ce1faa1ee5007f41a30c73e3bdf4cbf5593a5ba043986ac9ba24642b7",
    "arc": "4c06341c33c2ca1f86781dab0e829f88ad5b64be9fba56e56bc9ebdefc619e43",
    "landmarks": "cd938726adb1f15f361263cce2db9cb820c42585fa8796ec72ce19107f369a46",
    "lpips": "7be5be791159472b1fbf3c69796f7cb30dca7ad8466c2df70058c37116cdee02",
}
ARCHIVES = {
    "identity": "0ef360a72b4b8252352b018e953b51a669d924f4904b8cc631d33675d5258f37",
    "arc": "80ffe37d8a5940d59a7384c201a2a38d4741f2f3c51eef46ebb28218a7b0ca2f",
}
URL = {
    "identity": "https://raw.githubusercontent.com/clcarwin/sphereface_pytorch/master/model/sphere20a_20171020.7z",
    "arc": "https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_l.zip",
    "landmarks": "https://www.adrianbulat.com/downloads/python-fan/" + FILES["landmarks"],
    **{k: "https://download.pytorch.org/models/" + FILES[k] for k in ("pose", "lpips")},
}


def verify(folder):
    result = resources(folder, SHA)
    for k, v in result.items():
        if v != SHA[k]:
            raise ValueError(f"SHA256 mismatch for {FILES[k]}. Isolate it and rerun weights.")
    import lpips

    calibration = Path(lpips.__file__).parent / "weights/v0.1/alex.pth"
    if digest(calibration) != "df73285e35b22355a2df87cdb6b70b343713b667eddbda73e1977e0c860835c0":
        raise ValueError("Reinstall lpips==0.1.4")
    return result


def _download(url, raw):
    """Retry transient failures within this install. Only append a verified HTTP range."""
    for attempt in range(5):
        offset = raw.stat().st_size if raw.exists() else 0
        headers = {"Range": f"bytes={offset}-"} if offset else {}
        request = urllib.request.Request(url, headers=headers)
        try:
            with urllib.request.urlopen(request, timeout=45) as source:
                partial = source.status == 206
                if partial and not source.headers.get("Content-Range", "").startswith(
                    f"bytes {offset}-"
                ):
                    raise ValueError("Invalid download range. Use a verified offline copy.")
                length = source.headers.get("Content-Length")
                expected = (offset if partial else 0) + int(length) if length else None
                if partial:
                    total = source.headers["Content-Range"].split("/")[-1]
                    if total.isdigit():
                        expected = int(total)
                # A server ignoring Range returned the entire file, so restart.
                with raw.open("ab" if partial else "wb") as dest:
                    shutil.copyfileobj(source, dest, length=256 * 1024)
                if expected is not None and raw.stat().st_size != expected:
                    raise OSError("Truncated response")
                return
        except (OSError, http.client.HTTPException) as exc:
            if attempt == 4:
                raise RuntimeError(
                    "Weight download failed. Check the network and rerun weights or follow docs/resources.md."
                ) from exc
            print(f"Interrupted download. Retrying ({attempt + 1}/4).", flush=True)
            time.sleep(2**attempt)


def install(folder):
    folder.mkdir(parents=True, exist_ok=True)
    for k, name in FILES.items():
        target = folder / name
        if target.exists():
            if digest(target) != SHA[k]:
                raise ValueError(f"Refusing to overwrite {target}")
            continue
        print("Downloading", name, flush=True)
        with tempfile.TemporaryDirectory(dir=folder) as tmp:
            stage = Path(tmp) / name
            raw = Path(tmp) / "archive" if k in ARCHIVES else stage
            _download(URL[k], raw)
            if k in ARCHIVES and digest(raw) != ARCHIVES[k]:
                raise ValueError("Archive checksum mismatch")
            if k == "arc":
                with zipfile.ZipFile(raw) as z, z.open(name) as member, stage.open("xb") as dest:
                    shutil.copyfileobj(member, dest)
            if k == "identity":
                with py7zr.SevenZipFile(raw) as z:
                    if z.getnames() != [name]:
                        raise ValueError("Unexpected SphereFace contents")
                    z.extract(path=tmp, targets=[name])
            if digest(stage) != SHA[k]:
                raise ValueError(f"Failed to verify {name}")
            stage.rename(target)
    print("Verified", verify(folder))
