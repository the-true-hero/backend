"""Content-addressed catalog of originals, including uncompressed tar members."""

import csv
import hashlib
import json
import os
import sqlite3
import subprocess
import tarfile
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".gif", ".tif", ".tiff"}


def native_files(root):
    """Fetch flat NTFS names and attributes together, avoiding per-file WSL RPCs."""
    powershell = Path("/mnt/c/Windows/System32/WindowsPowerShell/v1.0/powershell.exe")
    if (
        not (root / "LAYOUT_REPORT.json").exists()
        or not str(root).startswith("/mnt/")
        or not powershell.exists()
    ):
        return None

    def win(path):
        return subprocess.check_output(["wslpath", "-w", str(path)], text=True).strip()

    def quote(text):
        return "'" + text.replace("'", "''") + "'"

    listing = root / "cache/native_scan.tsv"
    command = """$ErrorActionPreference='Stop'
$d=[IO.DirectoryInfo]::new(SOURCE)
$w=[IO.StreamWriter]::new(OUTPUT,$false,[Text.UTF8Encoding]::new($false))
try {
 $w.WriteLine("name`tbytes`tticks")
 $n=0
 foreach($f in $d.EnumerateFileSystemInfos()) {
  if(($f -is [IO.DirectoryInfo]) -or ($f.Attributes -band [IO.FileAttributes]::ReparsePoint)){exit 3}
  $w.WriteLine($f.Name+"`t"+$f.Length+"`t"+$f.LastWriteTimeUtc.Ticks)
  $n++
  if($n%25000 -eq 0){Write-Output "scan metadata $n"}
 }
} finally {$w.Dispose()}
""".replace("SOURCE", quote(win(root / "originals"))).replace(
        "OUTPUT", quote(win(listing))
    )
    result = subprocess.run(
        [str(powershell), "-NoProfile", "-NonInteractive", "-Command", command]
    )
    if result.returncode == 3:
        return None
    result.check_returncode()
    records = []
    with listing.open(encoding="utf-8-sig") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            path = root / "originals" / row["name"]
            if path.suffix.lower() in EXTENSIONS | {".tar"}:
                records.append(
                    (
                        path,
                        SimpleNamespace(
                            st_size=int(row["bytes"]),
                            st_mtime_ns=(int(row["ticks"]) - 621355968000000000) * 100,
                        ),
                    )
                )
    return sorted(records, key=lambda r: r[0])


def digest(stream):
    h = hashlib.sha256()
    for block in iter(lambda: stream.read(1024 * 1024), b""):
        h.update(block)
    return h.hexdigest()


def scan(root):
    root = Path(root).resolve()
    originals = root / "originals"
    originals.mkdir(parents=True, exist_ok=True)
    (root / "cache").mkdir(exist_ok=True)
    db = sqlite3.connect(str(root / "cache/catalog.sqlite3"))
    db.execute(
        "CREATE TABLE IF NOT EXISTS scans (path TEXT PRIMARY KEY, size INTEGER, mtime INTEGER, records TEXT)"
    )
    files = native_files(root)
    native = files is not None
    if files is None:
        files = []
        for folder, dirs, names in os.walk(originals, followlinks=False):
            dirs.sort()
            files.extend(
                (Path(folder) / n, None)
                for n in sorted(names)
                if (Path(n).suffix.lower() in EXTENSIONS | {".tar"})
            )
    cached_rows = {
        r[0]: r[1:] for r in db.execute("SELECT path,size,mtime,records FROM scans")
    }

    def inspect(task):
        path, st = task
        rel = path.relative_to(root).as_posix()
        try:
            st = st or path.stat()
            cached = cached_rows.get(rel)
            changed = not cached or cached[:2] != (st.st_size, st.st_mtime_ns)
            if not changed:
                records = json.loads(cached[2])
            else:
                if path.suffix.lower() == ".tar":
                    records = []
                    with tarfile.open(path, mode="r:") as tar:
                        for m in tar:
                            if (
                                not m.isfile()
                                or Path(m.name).suffix.lower() not in EXTENSIONS
                            ):
                                continue
                            with tar.extractfile(m) as f:
                                sha = digest(f)
                            records.append(
                                dict(
                                    id=sha,
                                    locator=dict(
                                        archive=rel,
                                        member=m.name,
                                        offset=m.offset_data,
                                        size=m.size,
                                    ),
                                )
                            )
                else:
                    with path.open("rb") as f:
                        sha = digest(f)
                    records = [dict(id=sha, locator=dict(path=rel))]
            return rel, st, records, changed, None
        except Exception as exc:
            return rel, None, None, False, repr(exc)

    items = {}
    errors = []
    count = 0
    workers = max(1, int(os.environ.get("TRUEHERO_SCAN_WORKERS", "8")))
    with nullcontext() if native else ThreadPoolExecutor(max_workers=workers) as pool:
        results = map(inspect, files) if native else pool.map(inspect, files)
        for i, (rel, st, records, changed, error) in enumerate(results):
            if error:
                errors.append(dict(path=rel, error=error))
                continue
            if changed:
                db.execute(
                    "INSERT OR REPLACE INTO scans VALUES (?,?,?,?)",
                    (rel, st.st_size, st.st_mtime_ns, json.dumps(records)),
                )
            for r in records:
                item = items.setdefault(r["id"], dict(id=r["id"], locators=[]))
                item["locators"].append(r["locator"])
                count += 1
            if (i + 1) % 1000 == 0 or Path(rel).suffix.lower() == ".tar":
                db.commit()
                print(
                    "scan",
                    i + 1,
                    "/",
                    len(files),
                    "images",
                    count,
                    "unique",
                    len(items),
                    flush=True,
                )
    db.commit()
    db.close()
    catalog = sorted(items.values(), key=lambda r: r["id"])
    payload = dict(
        schema=1,
        images=count,
        unique_images=len(catalog),
        exact_duplicates=count - len(catalog),
        errors=errors,
        items=catalog,
    )
    (root / "cache/catalog.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return payload


def read_image(root, record):
    import io

    from PIL import Image, ImageOps

    locator = record["locators"][0]
    if "path" in locator:
        source = Path(root) / locator["path"]
    else:
        with (Path(root) / locator["archive"]).open("rb") as f:
            f.seek(locator["offset"])
            data = f.read(locator["size"])
        if len(data) != locator["size"]:
            raise IOError("Truncated tar member")
        source = io.BytesIO(data)
    with Image.open(source) as src:
        im = ImageOps.exif_transpose(src).convert("RGBA")
        return Image.alpha_composite(Image.new("RGBA", im.size, "white"), im).convert(
            "RGB"
        )
