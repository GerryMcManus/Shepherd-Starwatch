#!/usr/bin/env python3
"""Download published ASTA files. Large images require an explicit --images flag."""
import argparse
import hashlib
from pathlib import Path
import ssl
import sys
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

RECORD = "https://zenodo.org/records/11642424"
ARCHIVE_MD5 = "37c6c2096c74ce22778d3baad056d0b9"


def checksum(path, algorithm="md5"):
    digest = hashlib.new(algorithm)
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download(url, destination, expected_md5=None):
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        if expected_md5 and checksum(destination) != expected_md5:
            raise ValueError(f"Existing file has the wrong checksum: {destination}. Move it aside before retrying.")
        print(f"Already present: {destination}")
        return
    partial = destination.with_name(destination.name + ".part")
    offset = partial.stat().st_size if partial.exists() else 0
    headers = {"User-Agent": "satellite-trail-id-learning/0.1"}
    if offset:
        headers["Range"] = f"bytes={offset}-"
    request = Request(url, headers=headers)
    try:
        import certifi
        context = ssl.create_default_context(cafile=certifi.where())
    except ImportError:
        context = ssl.create_default_context()
    with urlopen(request, timeout=90, context=context) as response:
        # If the server ignores Range, restart instead of appending a second copy.
        if response.status == 206:
            content_range = response.headers.get("Content-Range", "")
            if not content_range.startswith(f"bytes {offset}-"):
                raise ValueError("Server returned an unexpected byte range; partial file preserved.")
            mode = "ab"
        else:
            mode, offset = "wb", 0
        transferred, reported = offset, offset
        with partial.open(mode) as output:
            while chunk := response.read(1024 * 1024):
                output.write(chunk)
                transferred += len(chunk)
                if transferred - reported >= 128 * 1024 * 1024:
                    print(f"Downloaded {transferred / 1e9:.2f} GB", flush=True)
                    reported = transferred
    if expected_md5:
        print("Checking published MD5 checksum...", flush=True)
        if checksum(partial) != expected_md5:
            raise ValueError(f"Checksum mismatch. Partial file preserved at {partial}; move it aside before retrying.")
    partial.replace(destination)
    print(f"Saved {destination}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", action="store_true", help="Download the approximately 18 GB image archive")
    parser.add_argument("--catalog", action="store_true", help="Download only the approximately 1 MB application catalog")
    parser.add_argument("--output", type=Path, default=Path("data/raw/asta"))
    args = parser.parse_args()
    if not (args.images or args.catalog):
        parser.print_help()
        print("\nNothing downloaded. Begin with --catalog; use --images when ready for the large archive.")
        return
    try:
        if args.catalog:
            name = "Satellites_Catalog_Application.csv"
            download(f"{RECORD}/files/{name}?download=1", args.output / name)
        if args.images:
            name = "Processed.zip"
            print("Downloading approximately 18 GB. Extraction needs additional space.")
            download(f"{RECORD}/files/{name}?download=1", args.output / name, ARCHIVE_MD5)
    except (HTTPError, URLError, TimeoutError, OSError, ValueError) as exc:
        print(f"Download did not complete: {exc}\nPartial downloads are preserved. Retry later, or use {RECORD}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
