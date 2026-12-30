"""Build both source trees from a local Git checkout and compare full outputs."""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tarfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent


def run(*args, **kw):
    return subprocess.run(args, check=True, **kw)


def prepare(source, tree, root, drivers):
    root.mkdir()
    archive = root / "source.tar"
    run("git", "-C", source, "archive", "--format=tar", "-o", archive, tree)
    with tarfile.open(archive) as snapshot:
        snapshot.extractall(root, filter="data")
    archive.unlink()
    examples = root / "crates" / "lamport-core" / "examples"
    examples.mkdir(exist_ok=True)
    for name in drivers:
        shutil.copyfile(HERE / "drivers" / f"{name}.rs", examples / f"{name}.rs")
    executables = {}
    libs = set()
    for name in sorted(drivers):
        command = [
            "cargo",
            "build",
            "-p",
            "lamport-core",
            "--release",
            "--locked",
            "--example",
            name,
            "--message-format=json-render-diagnostics",
        ]
        log = run(
            *command,
            cwd=root,
            stdout=subprocess.PIPE,
            env={**os.environ, "CARGO_TARGET_DIR": str(root / "target")},
        )
        for row in log.stdout.splitlines():
            entry = json.loads(row)
            if entry.get("reason") != "compiler-artifact":
                continue
            if entry["target"]["name"] == "lamport_core":
                for path in entry["filenames"]:
                    if path.endswith(".rlib"):
                        libs.add(hashlib.sha256(Path(path).read_bytes()).hexdigest())
            if entry["target"]["name"] == name and entry.get("executable"):
                executables[name] = entry["executable"]
    if len(libs) != 1 or set(executables) != drivers:
        raise ValueError("example binaries must share one core library")
    print(tree, "core archive", libs.pop(), flush=True)
    return executables


def replay(roots, name, description, destination, cpu_sets):
    data = (HERE / "inputs" / f"{name}.tsv").read_bytes().splitlines(keepends=True)
    if len(data) != description["rows"]:
        raise ValueError("missing or extra input")
    driver = description["driver"]
    n = min(len(data), len(cpu_sets))
    stride = 10 if driver == "session" else 180 if driver == "cuts" else 1
    if driver == "discrete" and n != 1:
        # A step record expands to a variable number of rows.
        n = 1

    def one(index):
        cpus = ",".join(map(str, cpu_sets[index]))
        rows = data[index::n]
        results = {}
        for role, binaries in roots.items():
            chunks = rows if driver == "session" else [b"".join(rows)]
            outputs = []
            for chunk in chunks:
                proc = run(
                    "taskset",
                    "-c",
                    cpus,
                    binaries[driver],
                    input=chunk,
                    stdout=subprocess.PIPE,
                    env={**os.environ, "RAYON_NUM_THREADS": "2"},
                )
                outputs.extend(proc.stdout.splitlines(keepends=True))
            if driver != "discrete" and len(outputs) != len(rows) * stride:
                raise ValueError(f"partial output in {role} shard {index}")
            results[role] = outputs
        return results

    with ThreadPoolExecutor(max_workers=n) as pool:
        parts = list(pool.map(one, range(n)))
    for role in roots:
        out = destination / f"{name}-{role}.tsv"
        with out.open("xb") as stream:
            if n == 1:
                stream.writelines(parts[0][role])
            else:
                for i in range(len(data)):
                    start = (i // n) * stride
                    stream.writelines(parts[i % n][role][start : start + stride])
    print("completed", name, len(data), "input rows", flush=True)


def main():
    info = json.loads((HERE / "manifest.json").read_text())
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Git clone containing both trees")
    parser.add_argument("output", type=Path, help="new directory for complete paired outputs")
    parser.add_argument(
        "--case", action="append", choices=info["cases"], help="repeat as needed, default all"
    )
    parser.add_argument("--jobs", type=int, default=1, help="two available CPUs per job")
    args = parser.parse_args()
    cpus = sorted(os.sched_getaffinity(0))
    if not 1 <= args.jobs <= len(cpus) // 2:
        parser.error("need two available CPUs per job")
    pairs = [cpus[2 * i : 2 * i + 2] for i in range(args.jobs)]
    cases = args.case or list(info["cases"])
    if len(set(cases)) != len(cases):
        parser.error("select each case only once")
    run(sys.executable, HERE / "verify.py")
    drivers = {info["cases"][name]["driver"] for name in cases}
    args.output.mkdir()
    with TemporaryDirectory() as tmp:
        roots = {
            role: prepare(args.source.resolve(), info["trees"][role], Path(tmp) / role, drivers)
            for role in ("before", "after")
        }
        for name in cases:
            replay(roots, name, info["cases"][name], args.output, pairs)
        (args.output / "cases.txt").write_text("".join(f"{x}\n" for x in cases))
    run(sys.executable, HERE / "verify.py", "--replay", args.output)


if __name__ == "__main__":
    main()
