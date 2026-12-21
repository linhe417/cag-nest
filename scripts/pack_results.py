"""Packs everything that has to be sent back into one archive and checks it is complete.

Run from the repository root after the experiments:
    python scripts/pack_results.py [--orig DIR] [--partial] [--split-mb 1900] [--with-weights]

What goes in (all paths relative to the repository root):
  - results/: every *_worlds.pkl (shards *.NofM.pkl are left out when the
    merged file exists), every .txt/.json/.md/.csv/.png/.tsv, and results/logs/;
  - experiments/, scripts/, cag/, tests/ (all code, so new scripts are included);
  - changes.diff (made here with `diff -ruN` when --orig points to an unpacked
    copy of the original cag-code.zip; otherwise it must already exist);
  - MANIFEST.tsv (path, bytes, sha256 of every file) and CHECK.txt (the checks below).
Left out: the split cache ($PREP_CACHE), data/ (raw data and source weights;
--with-weights adds *.pt/*.pth/*.safetensors files found under results/ and
data/weights/), __pycache__.

Checks (any failure stops the script with exit code 1 unless --partial):
  1. results/protocol.md and results/summary.md exist and are not empty;
  2. changes.diff exists;
  3. every evaluation registered in results/runs.tsv (one line per
     scripts/run_rules.sh call) has its worlds file and the non-empty .txt and
     the .json of every evaluation script;
  4. every *_worlds.pkl found is readable (pickle header) and goes in the archive;
  5. after writing, every member is read back and its sha256 compared.
With --partial, failures are listed in CHECK.txt and the archive is still
written (for sending results of finished caches early).
Archives larger than --split-mb are cut into numbered parts; the commands to
join and check them are printed and written next to the parts (<archive name without .zip>.JOIN.txt).
"""
import argparse
import datetime
import hashlib
import os
import re
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
SCRIPTS = ["rules_extra", "rules_v3", "rules_support", "rules_mondrian", "rules_sens", "rules_local",
           "baselines_cached"]
CODE_DIRS = ["experiments", "scripts", "cag", "tests"]
TEXT_EXT = {".txt", ".json", ".md", ".csv", ".png", ".tsv", ".pdf"}
WEIGHT_EXT = {".pt", ".pth", ".safetensors"}
SHARD = re.compile(r"^(.*)\.\d+of\d+\.pkl$")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def registered_runs():
    runs = {}
    p = RES / "runs.tsv"
    if p.exists():
        for line in p.read_text(encoding="utf8").splitlines():
            parts = line.split("\t")
            if len(parts) >= 2 and parts[0]:
                runs[parts[0]] = parts[1]
    return runs


def world_files():
    pkls = sorted(RES.glob("*_worlds*.pkl"))
    names = {p.name for p in pkls}
    keep = []
    for p in pkls:
        m = SHARD.match(p.name)
        if m and f"{m.group(1)}.pkl" in names:
            continue
        keep.append(p)
    return keep


def collect(with_weights):
    files = set()
    for p in RES.rglob("*"):
        if p.is_file() and (p.suffix in TEXT_EXT or p.parent.name == "logs" or "logs" in p.parts):
            files.add(p)
    files.update(world_files())
    for d in CODE_DIRS:
        for p in (ROOT / d).rglob("*"):
            if p.is_file() and "__pycache__" not in p.parts and p.suffix not in WEIGHT_EXT:
                files.add(p)
    for name in ["README.md", "changes.diff", ".gitignore"]:
        if (ROOT / name).exists():
            files.add(ROOT / name)
    if with_weights:
        for base in [RES, ROOT / "data" / "weights"]:
            files.update(p for p in base.rglob("*") if p.is_file() and p.suffix in WEIGHT_EXT)
    return sorted(files)


def make_diff(orig):
    cmd = ["diff", "-ruN", "--exclude=results", "--exclude=data", "--exclude=__pycache__",
           "--exclude=changes.diff", str(orig), str(ROOT)]
    out = subprocess.run(cmd, capture_output=True)
    if out.returncode not in (0, 1):
        raise SystemExit("diff failed: " + out.stderr.decode(errors="replace"))
    text = out.stdout
    for path, label in [(orig, "a"), (ROOT, "b")]:
        for form in {str(path), str(path).replace("\\", "\\\\"), path.as_posix()}:
            text = text.replace(f'"{form}'.encode(), f'"{label}'.encode()).replace(form.encode(), label.encode())
    (ROOT / "changes.diff").write_bytes(text)


def checks():
    problems = []
    for name in ["protocol.md", "summary.md"]:
        p = RES / name
        if not p.exists() or p.stat().st_size == 0:
            problems.append(f"missing or empty: results/{name}")
    if not (ROOT / "changes.diff").exists():
        problems.append("missing: changes.diff (pass --orig DIR to create it)")
    runs = registered_runs()
    if not runs:
        problems.append("results/runs.tsv is missing or empty: no evaluation registered")
    for name, wfile in runs.items():
        if not (RES / wfile).exists():
            problems.append(f"{name}: worlds file results/{wfile} is missing")
        for s in SCRIPTS:
            txt, js = RES / f"{s}_{name}.txt", RES / f"{s}___{name}__.json"
            if not txt.exists() or txt.stat().st_size == 0:
                problems.append(f"{name}: results/{txt.name} missing or empty")
            if not js.exists():
                problems.append(f"{name}: results/{js.name} missing")
        if not (RES / "logs" / name).is_dir():
            problems.append(f"{name}: results/logs/{name}/ missing")
    for p in world_files():
        with open(p, "rb") as f:
            if f.read(1) != b"\x80":
                problems.append(f"{p.name}: not a pickle file")
    return runs, problems


def split(path, mb):
    size, part, paths = path.stat().st_size, 1 << 20, []
    chunk = mb * part
    with open(path, "rb") as f:
        i = 1
        while True:
            data = f.read(chunk)
            if not data:
                break
            q = path.with_name(f"{path.name}.{i:03d}")
            q.write_bytes(data)
            paths.append(q)
            i += 1
    path.unlink()
    return size, paths


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--orig", help="unpacked original cag-code directory, for changes.diff")
    ap.add_argument("--partial", action="store_true", help="write the archive even if checks fail")
    ap.add_argument("--split-mb", type=int, default=1900)
    ap.add_argument("--with-weights", action="store_true")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    if a.orig:
        make_diff(Path(a.orig).resolve())
    runs, problems = checks()
    stamp = datetime.date.today().isoformat()
    out = Path(a.out) if a.out else ROOT.parent / f"cluster_results_{stamp}{'_partial' if a.partial else ''}.zip"
    out.parent.mkdir(parents=True, exist_ok=True)
    files = collect(a.with_weights)
    worlds = [p for p in files if p.suffix == ".pkl"]
    lines = [f"created {datetime.datetime.now().isoformat(timespec='seconds')}",
             f"evaluations registered: {len(runs)}", f"worlds files: {len(worlds)}",
             *[f"  {p.name}  {p.stat().st_size / 1e6:.1f} MB" for p in worlds],
             f"files: {len(files)}", "problems:" if problems else "problems: none",
             *[f"  - {x}" for x in problems]]
    print("\n".join(lines))
    if problems and not a.partial:
        print("\nNot complete. Fix the problems above, or use --partial to send what is finished.")
        sys.exit(1)
    manifest = ["path\tbytes\tsha256"]
    digests = {}
    for p in files:
        rel = p.relative_to(ROOT).as_posix()
        digests[rel] = sha256(p)
        manifest.append(f"{rel}\t{p.stat().st_size}\t{digests[rel]}")
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED, allowZip64=True) as z:
        for p in files:
            z.write(p, "cag-code/" + p.relative_to(ROOT).as_posix())
        z.writestr("cag-code/MANIFEST.tsv", "\n".join(manifest) + "\n")
        z.writestr("cag-code/CHECK.txt", "\n".join(lines) + "\n")
    with zipfile.ZipFile(out) as z:
        for rel, d in digests.items():
            h = hashlib.sha256()
            with z.open("cag-code/" + rel) as f:
                for block in iter(lambda: f.read(1 << 20), b""):
                    h.update(block)
            if h.hexdigest() != d:
                sys.exit(f"read-back mismatch: {rel}")
    total = sha256(out)
    print(f"\nwritten {out} ({out.stat().st_size / 1e6:.1f} MB), all {len(digests)} files read back OK")
    print(f"sha256 {total}")
    if out.stat().st_size > a.split_mb * (1 << 20):
        _, parts = split(out, a.split_mb)
        join = [f"{len(parts)} parts of {out.name}",
                f"join on Linux/macOS: cat {out.name}.[0-9][0-9][0-9] > {out.name}",
                f"join on Windows:     copy /b {'+'.join(p.name for p in parts)} {out.name}",
                f"then check: sha256 of {out.name} must be {total}"]
        out.with_suffix(".JOIN.txt").write_text("\n".join(join) + "\n", encoding="utf8")
        print("\n".join(join))


if __name__ == "__main__":
    main()
