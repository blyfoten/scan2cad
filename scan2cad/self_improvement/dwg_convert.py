"""Convert DWG ground-truth drawings to DXF so the benchmark can read them.

ezdxf cannot open DWG at all, so every DWG in examples/ground_truth/ is skipped by the
ground-truth evaluation. Converting them is the cheapest way to enlarge the corpus.

There is no pure-Python DWG reader, so this shells out to a converter:

  1. ODA File Converter (free, https://www.opendesign.com/guestfiles/oda_file_converter)
     -- installs to C:\\Program Files\\ODA\\ODAFileConverter\\ and is what ezdxf's odafc
     addon drives.
  2. LibreDWG's dwg2dxf, if it is on PATH.

Usage:
    python -m scan2cad.self_improvement.dwg_convert
    python -m scan2cad.self_improvement.dwg_convert --dir examples/ground_truth --version R2013
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
from typing import List, Optional, Tuple

# DWG format markers, for reporting which release a file claims to be.
VERSION_MARKERS = {
    "AC1015": "R2000",
    "AC1018": "R2004",
    "AC1021": "R2007",
    "AC1024": "R2010",
    "AC1027": "R2013",
    "AC1032": "R2018",
}


def dwg_release(path: str) -> str:
    """Reads the 6-byte version marker at the head of a DWG file."""
    try:
        with open(path, "rb") as fh:
            marker = fh.read(6).decode("ascii", "replace")
    except OSError:
        return "unreadable"
    return VERSION_MARKERS.get(marker, marker)


def find_converter() -> Tuple[Optional[str], str]:
    """Returns (kind, detail) for the first available converter, or (None, reason)."""
    try:
        from ezdxf.addons import odafc

        if odafc.is_installed():
            return ("odafc", str(odafc.get_win_exec_path() or "ODA File Converter"))
    except Exception:
        pass

    dwg2dxf = shutil.which("dwg2dxf")
    if dwg2dxf:
        return ("dwg2dxf", dwg2dxf)

    return (None, "no DWG converter found")


def convert_file(src: str, dest: str, kind: str, version: str = "R2013") -> bool:
    """Converts one DWG to DXF. Returns True on success."""
    if kind == "odafc":
        from ezdxf.addons import odafc

        odafc.convert(src, dest, version=version, replace=True)
        return os.path.exists(dest)

    if kind == "dwg2dxf":
        res = subprocess.run(
            ["dwg2dxf", "-o", dest, src],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False,
        )
        if res.returncode != 0:
            stderr = res.stderr.decode("utf-8", "replace").strip()
            raise RuntimeError(stderr or f"dwg2dxf exited {res.returncode}")
        return os.path.exists(dest)

    raise ValueError(f"unknown converter: {kind}")


def convert_directory(directory: str, version: str = "R2013", overwrite: bool = False) -> List[dict]:
    """Converts every DWG in `directory` to a sibling DXF."""
    directory = os.path.abspath(directory)
    dwgs = sorted(f for f in os.listdir(directory) if f.lower().endswith(".dwg"))

    if not dwgs:
        print(f"No DWG files in {directory}")
        return []

    kind, detail = find_converter()
    print(f"Found {len(dwgs)} DWG file(s) in {directory}")
    for name in dwgs:
        print(f"    {name}  ({dwg_release(os.path.join(directory, name))})")

    if kind is None:
        print(
            "\nNo DWG converter is available on this machine, and there is no pure-Python\n"
            "DWG reader to fall back on. Install one of:\n\n"
            "  ODA File Converter (free)\n"
            "      https://www.opendesign.com/guestfiles/oda_file_converter\n"
            "      ezdxf finds it automatically once installed.\n\n"
            "  LibreDWG (dwg2dxf on PATH)\n"
            "      https://www.gnu.org/software/libredwg/\n\n"
            "Then re-run this command; conversion and the benchmark are fully scripted from here."
        )
        return []

    print(f"\nUsing {kind}: {detail}\n")

    results = []
    for name in dwgs:
        src = os.path.join(directory, name)
        dest = os.path.splitext(src)[0] + ".dxf"
        if os.path.exists(dest) and not overwrite:
            print(f"    [skip]  {name} -> {os.path.basename(dest)} already exists")
            results.append({"source": name, "status": "skipped"})
            continue
        try:
            ok = convert_file(src, dest, kind, version=version)
            status = "converted" if ok else "failed"
            print(f"    [{'ok' if ok else 'fail'}]    {name} -> {os.path.basename(dest)}")
            results.append({"source": name, "status": status, "dxf": dest if ok else None})
        except Exception as e:
            print(f"    [fail]  {name}: {e}")
            results.append({"source": name, "status": "failed", "error": str(e)})

    done = sum(1 for r in results if r["status"] == "converted")
    print(f"\nConverted {done} of {len(dwgs)} file(s).")
    return results


def main():
    parser = argparse.ArgumentParser(description="Convert DWG ground truth to DXF for the benchmark")
    parser.add_argument("--dir", default="examples/ground_truth", help="Directory holding the DWG files")
    parser.add_argument("--version", default="R2013", help="Target DXF version (default: R2013)")
    parser.add_argument("--overwrite", action="store_true", help="Replace existing DXF files")
    args = parser.parse_args()

    convert_directory(args.dir, version=args.version, overwrite=args.overwrite)


if __name__ == "__main__":
    main()
