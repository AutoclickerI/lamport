"""Verify two independent replays. Summarize time only after exact result checks."""

import argparse
import hashlib
import json
import math
import statistics
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def records(path):
    content = path.read_text(encoding="utf-8")
    require(content.endswith("\n"), f"partial file {path}")
    return [s.split("\t") for s in content.splitlines()]


def outputs(root, case, labels, size, *, session=False, steps=False):
    a, b = [records(root / f"{case}-{tag}.tsv") for tag in labels]
    require(len(a) == len(b) == size, (case, "count", len(a), len(b)))
    for i, (x, y) in enumerate(zip(a, b, strict=True)):
        left, right = x, y
        if session:
            require(len(left) == len(right) == 9, (case, i, "session columns"))
            require(min(int(left[2]), int(right[2])) > 0, (case, i, "timer"))
            left, right = left[:2] + left[3:], right[:2] + right[3:]
        index = 5 if steps else 2 if session else 1
        require(len(left[index]) == 64 and len(bytes.fromhex(left[index])) == 32, (case, i, "hash"))
        require(left == right, (case, i, left, right))
    return a, b


def search_record(row):
    return (
        len(row) == 7
        and row[2] in {"plan", "none"}
        and len(row[1]) == 64
        and len(bytes.fromhex(row[1])) == 32
        and all(x.isascii() and x.isdigit() for x in row[3:])
    )


def session_checks(inputs, before, after, label):
    phases = [
        "first",
        "repeat",
        "latency",
        "one-stage",
        "longer",
        "skew",
        "precision",
        "one-group",
        "even",
        "again",
    ]
    sequence = [[v[0], p] for v in inputs for p in phases]
    require([r[:2] for r in before] == sequence, "ordering")
    for j in range(0, len(before), 10):
        require(
            before[j][3:] == before[j + 1][3:] == before[j + 9][3:],
            f"warm or revisit changed in {label} at {j}",
        )
    changed = sum(a[3:] != b[3:] for a, b in zip(before[::10], before[2::10], strict=True))
    require(all(search_record([r[0], *r[3:]]) for r in before), (label, "session fields"))
    plans = sum(r[4] == "plan" for r in before)
    require(plans > 0, (label, "no plan"))
    print(
        label,
        len(inputs),
        "sessions,",
        len(before),
        "matches,",
        plans,
        "plans,",
        changed,
        "TTFT outputs changed",
    )
    for phase, indices in [
        ("first", [0]),
        ("repeat", [1]),
        ("changes", range(2, 9)),
        ("revisit", [9]),
    ]:
        a, b = [
            [sum(int(rows[j + x][2]) for x in indices) for j in range(0, len(rows), 10)]
            for rows in (before, after)
        ]
        print(
            phase,
            "ms",
            *(round(sum(v) / 1e6, 5) for v in [a, b]),
            "faster",
            sum(u > v for u, v in zip(a, b, strict=True)),
            "slower",
            sum(u < v for u, v in zip(a, b, strict=True)),
        )


def relabelled(path, expected, *, negative=False):
    rows = records(path)
    require(len(rows) == len(expected) == 6, "inventory test coverage")
    affected = returned = 0
    for entry, example in zip(rows, expected, strict=True):
        ident, code, failures, plans, *hashes = entry
        require(ident == example[0] and len(hashes) == 5, "inventory input order")
        require(hashlib.sha256("\n".join(hashes).encode()).hexdigest() == code, "inventory digest")
        require(hashes[0] == hashes[-1] and hashes[1] == hashes[2], "inventory drift")
        pairs = [pair.split(" ") for pair in hashes]
        require(
            all(len(p) == 2 and all(len(bytes.fromhex(v)) == 32 for v in p) for p in pairs),
            "inventory answers",
        )
        require(sum(x != y for x, y in pairs) == int(failures), "inventory mismatch count")
        require(0 <= int(plans) <= 5, "inventory number of plans")
        affected += int(failures)
        returned += int(plans)
    require(returned == 30, "expected 30 nonempty layer maps")
    require(affected == (18 if negative else 0), "stale inventory results")
    print(
        "inventory",
        "rejected control" if negative else "accepted",
        affected,
        "mismatches in 30 checks,",
        returned,
        "nonempty",
    )
    return rows


def cutoffs(root, case, roles, inputs):
    require(inputs == [["embedded"]], "external cutoff inputs")
    a, b = [records(root / f"{case}-{role}.tsv") for role in roles]
    require(len(a) == 180 and a == b, "changed partition result")
    require(all(len(r) == 5 and len(bytes.fromhex(r[3])) == 32 for r in a), "partition digest")
    groups = set()
    for i in range(0, 180, 15):
        part = a[i : i + 15]
        stem = part[0][0].rsplit("-", 1)[0]
        groups.add(stem)
        require([r[0] for r in part] == [f"{stem}-{j}" for j in range(15)], "partition order")
        ref = part[1]
        require(ref[1:3] == ["None", "plan"] and ref[4].startswith("Some("), "cutoff reference")
        time_bits = int(ref[4][5:-1])
        require(
            part[2][1] == ref[4]
            and part[3][1] == f"Some({time_bits + 1})"
            and part[4][1] == f"Some({time_bits - 1})",
            "neighboring cutoffs",
        )
        require(
            all(part[j][2] == "none" and part[j][4] == "None" for j in (0, 2, 4, 6)),
            "strict cutoff",
        )
        require(
            all(part[j][2:] == ref[2:] for j in (3, 5, 7, 8, 14)), "restored unrestricted solve"
        )
    require(
        len(groups) == 12 and Counter(r[2] for r in a) == {"plan": 132, "none": 48},
        "partition coverage",
    )
    print("180 matching partition results including all 12 exact cutoff ties")


def coverage(root, cases):
    roles = ["before", "after"]
    for case, config in cases.items():
        driver, count = config["driver"], config["rows"]
        inputs = records(HERE / "inputs" / f"{case}.tsv")
        require(len(inputs) == count, (case, "input count"))
        if driver == "cuts":
            cutoffs(root, case, roles, inputs)
        elif driver == "identities":
            a, b = [relabelled(root / f"{case}-{tag}.tsv", inputs) for tag in roles]
            require(a == b, "different inventory replay results")
        elif driver == "session":
            a, b = outputs(root, case, roles, count * 10, session=True)
            session_checks(inputs, a, b, case)
        elif driver == "discrete":
            n = sum(
                14 if row[2] != "0" else 9
                for row in records(root / f"{case}-before.tsv")
                if row[1] == "base"
            )
            a, _ = outputs(root, case, roles, n, steps=True)
            phases = [
                "base",
                "skew",
                "skew-again",
                "reverse",
                "rotate",
                "sparse",
                "bad-tier",
                "fp8",
                "revisit",
            ]
            moep = ["route", "one-replica", "redundant", "empty-population", "wrong-sum"]
            rows = defaultdict(dict)
            for ident, phase, experts, devices, state, code in a:
                require(phase not in rows[ident], (case, ident, phase, "duplicate"))
                require(state in {"ok", "infeasible", "error"}, (case, ident, "unexpected status"))
                rows[ident][phase] = (int(experts), int(devices), state, code)
            require(n == 2440 and len(rows) == 220, "step count")
            require(list(rows) == [x[0] for x in inputs], "step ordering")
            for ident, checks in rows.items():
                experts = checks["base"][0]
                require(
                    set(checks) == set(phases + (moep if experts else [])), (ident, "step coverage")
                )
                require(
                    checks["skew"] == checks["skew-again"] == checks["revisit"],
                    (ident, "step drift"),
                )
                require(checks["bad-tier"][2] == "error", (ident, "invalid tier"))
                if experts:
                    for key in ("empty-population", "wrong-sum"):
                        require(checks[key][2] == "error", (ident, key))
            require(
                any(v["redundant"][2] != "error" for v in rows.values() if "redundant" in v),
                "missing valid replicated experiment",
            )
            require(any(v["skew"] != v["reverse"] for v in rows.values()), "reversal had no effect")
            counts = Counter(x[4] for x in a)
            require(
                counts == {"ok": 573, "infeasible": 1334, "error": 533}, (case, "outcomes", counts)
            )
            print(case, n, "matches", dict(counts))
        else:
            a, _ = outputs(root, case, roles, count)
            require([r[0] for r in a] == [r[0] for r in inputs], (case, "row order"))
            if driver == "audit":
                require(all(search_record(r) for r in a), (case, "outcomes"))
                print(case, count, "matches", dict(Counter(x[2] for x in a)))
            else:
                print(case, count, "matches")


def timing(folder):
    for path in sorted(folder.glob("*.jsonl")):
        data = defaultdict(lambda: defaultdict(list))
        launches = defaultdict(dict)
        arm_order = {}
        seen = set()
        for line in path.read_text().splitlines():
            x = json.loads(line)
            raw = x["sample"]
            times, iters = raw["times"], raw["iters"]
            require(
                all(isinstance(v, (float, int)) and not isinstance(v, bool) for v in times + iters)
                and len(times) == len(iters) >= 10
                and all(math.isfinite(v) and v > 0 for v in times + iters),
                f"bad samples {path}",
            )
            if raw["sampling_mode"] == "Linear":
                ns = sum(t * n for t, n in zip(times, iters, strict=True)) / sum(
                    n * n for n in iters
                )
            else:
                require(raw["sampling_mode"] == "Flat", "unsupported Criterion mode")
                ns = statistics.mean(t / n for t, n in zip(times, iters, strict=True))
            case = x["case"]
            item = (x["launch"], case)
            arm_order.setdefault(x["launch"], x["arm"])
            require(x["arm"] == arm_order[x["launch"]], "mixed launch")
            launches[x["launch"]][case] = ns
            require(item not in seen, "duplicate timed sample")
            seen.add(item)
            data[x["arm"]][case].append(ns)
        reference = (
            {"before", "after", "pr473"}
            if path.stem in {"open-comparison", "three-core"}
            else {"before", "after"}
        )
        require(
            set(data) == reference
            and len({len(samples) for suite in data.values() for samples in suite.values()}) == 1,
            "missing or unequal timed arms",
        )
        is_step = path.stem.startswith("step-")
        count = 18 if path.stem in {"open-comparison", "three-core"} else 8 if is_step else 4
        require(len(launches) == count, "launch count")
        if count == 18:
            all_orders(list(arm_order.items()))
        else:
            order = "ABBABAAB" if is_step else "ABBA" if path.stem == "search-a" else "BAAB"
            require(
                list(arm_order.values()) == [{"A": "before", "B": "after"}[k] for k in order],
                "launch order",
            )
        template = set(launches[1])
        expected = (
            {"step/deepseek-v3-ep-sn40l", "step/dense-70b-corsair", "step/dense-70b-per-layer"}
            if is_step
            else {
                "search/dense-405b-h100x64",
                "search/dense-405b-sn40l-64",
                "search/moe-1t-h100x1024",
            }
        )
        require(template == expected, "wrong benchmark")
        require(
            len(template) == 3 and all(set(items) == template for items in launches.values()),
            "missing case",
        )
        require(sorted(launches) == list(range(1, len(launches) + 1)), "missing launch")
        for first in range(1, len(launches) + 1, len(reference)):
            window = [arm_order[i] for i in range(first, first + len(reference))]
            require(set(window) == reference, "unbalanced launch block")
        for arm, suites in data.items():
            lengths = {len(v) for v in suites.values()}
            require(len(suites) == 3 and len(lengths) == 1 and min(lengths) >= 2, path)
            sums = [sum(items.values()) for j, items in launches.items() if arm_order[j] == arm]
            for name, values in [*suites.items(), ("sum", sums)]:
                q = statistics.quantiles(values, n=4, method="inclusive")
                print(
                    path.stem,
                    arm,
                    name,
                    len(values),
                    "launches, ns, Q1/median/Q3",
                    *(round(v, 1) for v in q),
                )


def all_orders(sequence):
    labels = {"before", "after", "pr473"}
    require([n for n, _ in sequence] == list(range(1, 19)), "incomplete sequence")
    groups = {tuple(s for _, s in sequence[k : k + 3]) for k in range(0, 18, 3)}
    require(len(groups) == 6 and all(set(g) == labels for g in groups), "unbalanced permutations")


def machine_sizing():
    runs = defaultdict(list)
    for idx, arm, *row in records(HERE / "sessions/machines.tsv"):
        require(len(row) == 8 and len(bytes.fromhex(row[7])) == 32, "machine columns")
        require(math.isfinite(float(row[6])) and float(row[6]) > 0, "sizing duration")
        runs[int(idx), arm].append(row)
    all_orders(list(runs))
    expected = None
    times = defaultdict(list)
    for (_, arm), case in runs.items():
        view = [row[:6] + row[7:] for row in case]
        require(len(case) == 9 and sum(int(r[2]) for r in case) == 88, "machine coverage")
        if expected is None:
            expected = view
        require(view == expected, "sizing mismatch")
        times[arm].append(sum(float(r[6]) for r in case))
    for arm, values in times.items():
        print(
            "machine sequence",
            arm,
            "ms, Q1/median/Q3",
            *(round(x, 3) for x in statistics.quantiles(values, n=4, method="inclusive")),
        )


def repeated_queries(filename):
    launches = defaultdict(list)
    for trial, arm, *row in records(HERE / "sessions" / filename):
        launches[(int(trial), arm)].append(row)
    inputs = records(HERE / "inputs/query-series.tsv")
    phases = [
        "first",
        "repeat",
        "latency",
        "one-stage",
        "longer",
        "skew",
        "precision",
        "one-group",
        "even",
        "again",
    ]
    require(len(inputs) == 3, "three queries per launch")
    all_orders(list(launches))
    expected = [[row[0], phase] for row in inputs for phase in phases]
    reference = None
    by_arm = defaultdict(list)
    for (_, arm), rows in launches.items():
        require([r[:2] for r in rows] == expected, "incomplete changing queries")
        require(
            all(len(r) == 9 and search_record([r[0], *r[3:]]) for r in rows),
            "changing query fields",
        )
        answers = [r[:2] + r[3:] for r in rows]
        for j in range(0, len(answers), 10):
            require(
                answers[j][2:] == answers[j + 1][2:] == answers[j + 9][2:],
                "unstable changing query",
            )
        if reference is None:
            reference = answers
        require(answers == reference, f"changing queries differ in {arm}")
        took = [int(row[2]) for row in rows]
        require(all(t > 0 for t in took), "non-positive duration")
        by_arm[arm].append(
            [
                sum(took[j] for j in range(len(took)) if j % len(phases) in indices)
                for indices in ([0], [1], range(2, 9), [9])
            ]
        )
    require(set(by_arm) == {"before", "after", "pr473"}, "missing arm")
    require(len({len(v) for v in by_arm.values()}) == 1, "unequal repetitions")
    for arm, trials in by_arm.items():
        for phase, durations in zip(
            ["first", "repeat", "changes", "revisit"], zip(*trials, strict=True), strict=True
        ):
            q = statistics.quantiles(durations, n=4, method="inclusive")
            print("queries", arm, phase, "ns, Q1/median/Q3", *(round(v, 1) for v in q))


def historical_checks(info):
    calibration = HERE / "controls"
    a, b = [records(calibration / f"changed-{side}.tsv") for side in ["before", "after"]]
    failed = relabelled(
        calibration / "stale-inventory.tsv", records(HERE / "inputs/identities.tsv"), negative=True
    )
    baseline = records(HERE / "results/identities-before.tsv")
    require(
        all(
            [pair.split()[1] for pair in r[4:]] == [pair.split()[1] for pair in b0[4:]]
            for r, b0 in zip(failed, baseline, strict=True)
        ),
        "inventory negative changed the fresh reference",
    )
    require(
        [row[0] for row in a] == [row[0] for row in records(HERE / "inputs/deltas.tsv")],
        "historical inputs",
    )
    require(
        len(a) == len(b) == 22
        and all(x[0] == y[0] and x[1] != y[1] for x, y in zip(a, b, strict=True)),
        "missed a historical counterexample",
    )
    for case, n in [("deltas", 22), ("positive", 352)]:
        reference, _ = outputs(calibration, case, ("base", "accepted"), n)
        require(
            reference == records(HERE / "results" / f"{case}-before.tsv"),
            "accepted control no longer matches archived baseline",
        )
    known = records(calibration / "zero-demand.tsv")
    require(len(known) == 1 and info["bad_assignment_line"] == 6594, "tier coverage")
    for role in ("before", "after"):
        observed = records(HERE / "results" / f"original-{role}.tsv")[6593]
        wrong = known[0]
        require(
            len(wrong) == 7
            and len(bytes.fromhex(wrong[1])) == 32
            and observed[0] == wrong[0]
            and observed[2:] == wrong[2:]
            and observed[1] != wrong[1],
            "undetected changed tier with equal counts",
        )
    print("Checked 22 changed rows, one changed tier with equal counts, and 374 accepted pairs.")


def compare_rebuild(results, cases):
    for name, cfg in cases.items():
        for role in ("before", "after"):
            file = f"{name}-{role}.tsv"
            live = records(results / file)
            original = records(HERE / "results" / file)
            if cfg["driver"] == "session":
                live = [r[:2] + r[3:] for r in live]
                original = [r[:2] + r[3:] for r in original]
            require(
                live == original, (role, name, "recompiled outputs differ from measured outputs")
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay", type=Path, help="fresh results written by replay.py")
    args = parser.parse_args()
    listed = set()
    for row in (HERE / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
        hexdigest, file = row.split("  ")
        path = (HERE / file).resolve()
        require(path.is_relative_to(HERE) and file not in listed and path.is_file(), file)
        require(digest(path) == hexdigest, file)
        listed.add(file)
    present = {
        p.relative_to(HERE).as_posix()
        for folder in ["inputs", "results", "controls", "drivers", "timing", "sessions"]
        for p in (HERE / folder).rglob("*")
        if p.is_file()
    }
    require(
        present <= listed and {"verify.py", "replay.py", "manifest.json"} <= listed,
        "unlisted artifact",
    )
    info = json.loads((HERE / "manifest.json").read_text())
    results = args.replay or HERE / "results"
    cases = info["cases"]
    baseline = info["control_replay"]
    require(
        baseline
        == {
            "before_reused": 17839,
            "before_fresh": 1100,
            "after_fresh": 18939,
            "control_checks": [59, 89],
        },
        "reference coverage",
    )
    require(
        set(cases)
        == {
            "original",
            "expanded",
            "deltas",
            "positive",
            "shadow",
            "confirm",
            "sentinel",
            "contract",
            "contract-sessions",
            "frontier",
            "frontier-sessions",
            "transit",
            "transit-sessions",
            "ahead",
            "ahead-sessions",
            "hidden",
            "hidden-sessions",
            "cutoffs",
            "sessions",
            "confirm-sessions",
            "reserved-sessions",
            "moments",
            "identities",
        },
        "incomplete suite",
    )
    require(
        {p.name for p in (HERE / "timing").glob("*.jsonl")}
        == {
            "search-a.jsonl",
            "search-b.jsonl",
            "step-a.jsonl",
            "step-b.jsonl",
            "open-comparison.jsonl",
            "three-core.jsonl",
        },
        "incomplete timing files",
    )
    require(
        cases["original"]["rows"] == 11096 and cases["expanded"]["rows"] == 6083,
        "public input count",
    )
    for case in (
        "shadow",
        "confirm",
        "sentinel",
        "contract",
        "frontier",
        "transit",
        "ahead",
        "hidden",
        "moments",
    ):
        require(cases[case]["rows"] == 220, "request count")
    for case in (
        "sessions",
        "confirm-sessions",
        "reserved-sessions",
        "contract-sessions",
        "frontier-sessions",
        "transit-sessions",
        "ahead-sessions",
        "hidden-sessions",
    ):
        require(cases[case]["rows"] == 55, "session count")
    for name, case in cases.items():
        required = {
            "cutoffs": "cuts",
            "deltas": "history",
            "moments": "discrete",
            "identities": "identities",
        }.get(name, "session" if name.endswith("sessions") else "audit")
        require(case["driver"] == required, (name, "driver"))
    historical = {
        tuple(row[1:])
        for name in ["original", "expanded", "positive"]
        for row in records(HERE / "inputs" / f"{name}.tsv")
    }
    require(len(historical) == 11480, "public argument count")
    for name in [
        "shadow",
        "confirm",
        "sentinel",
        "contract",
        "frontier",
        "transit",
        "ahead",
        "hidden",
    ]:
        require(
            digest(HERE / "inputs" / f"{name}.tsv") == info["sealed_requests"][name], f"seal {name}"
        )
        rows = records(HERE / "inputs" / f"{name}.tsv")
        sample = {tuple(row[1:]) for row in rows}
        require(len(sample) == 220 and not historical.intersection(sample), f"overlap in {name}")
        require(
            len({r[1] for r in rows}) == 55 and len({r[2] for r in rows}) == 44,
            (name, "input families"),
        )
        companion = (
            "sessions"
            if name == "shadow"
            else "reserved-sessions"
            if name == "sentinel"
            else name + "-sessions"
        )
        live = records(HERE / "inputs" / f"{companion}.tsv")
        require(
            len(live) == 55 and len({v[0] for v in live}) == 55 and all(v in rows for v in live),
            (companion, "unrelated requests"),
        )
        historical.update(sample)
        print(
            name,
            "distinct model and machine counts",
            *(len({row[j] for row in rows}) for j in (1, 2)),
        )
    require(len(historical) == 13240, "unique arguments")
    for name, n in {"positive": 352, "deltas": 22, "identities": 6}.items():
        require(cases[name]["rows"] == n, ("historical coverage", name))
    if args.replay:
        selected = (results / "cases.txt").read_text().splitlines()
        require(
            selected and set(selected) <= cases.keys() and len(set(selected)) == len(selected),
            "missing, duplicate or unknown replay",
        )
        cases = {name: cases[name] for name in selected}
    if args.replay:
        compare_rebuild(results, cases)
    coverage(results, cases)
    historical_checks(info)
    timing(HERE / "timing")
    for filename in ("query-series.tsv", "query-three.tsv"):
        print(filename)
        repeated_queries(filename)
    machine_sizing()


if __name__ == "__main__":
    main()
