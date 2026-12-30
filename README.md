# Reproducing the split search measurements

This package accompanies [Lamport challenge 9](https://github.com/inferphysics/lamport/issues/40). The entry is by @AutoclickerI, who is responsible for it. OpenAI Codex implemented and tested the change and prepared this report. DeepSeek assisted with independent design and review.

The primary measurement is the unmodified Rust search benchmark. Its repeated calls allow the same placement subproblems to recur. The first call in a fresh process, changing requests, and changing machines are reported separately. The machine descriptions and edited machine parameters are simulation inputs. These tests ran on CPUs and measure no accelerator throughput.

## Verify the supplied measurements

Use Python 3.12 on Linux. From this directory run

```sh
sha256sum -c --quiet SHA256SUMS
python3 -B verify.py
```

`manifest.json` names both Git trees, the executable digests, the release library used by each arm, the comparison revision and the input counts. A rebuild at a different absolute path can give a different executable hash. Each set of measured Rust executables used one release library per arm. The Python bindings are separate builds for the Python checks.

To rerun the outputs, use a non-shallow Git clone that contains the base and the entry. The working tree can stay at either revision. The command extracts fresh temporary source directories by Git tree ID. The result directory must be new. Two available logical CPUs are required per job. Run a small check first.

```sh
python3 -B replay.py /path/to/lamport /tmp/placement-small --case identities --case deltas --case moments
python3 -B replay.py /path/to/lamport /tmp/placement-full --jobs 1
```

The full run includes expensive integer programs. It can take hours. To divide it across CPUs on a dedicated host, increase the job count. Each job has two CPUs. Output ordering is reconstructed from the original request order. The command checks before and after on the same host, then compares every result with the archived release, ignoring only the session clocks. The verifier also checks the archived historical controls. Use `verify.py --replay /tmp/placement-full` to repeat that check.

## What the checks establish

* The two public input files have 11,096 and 6,083 records. Together they have 11,480 distinct argument tuples after discarding row labels. The sources are the [post-441 records](https://github.com/xieshubin2020/lamport/tree/991c162824fbd76fbbbe544d7bd30a5c947feff6/after-441) for [PR 438](https://github.com/inferphysics/lamport/pull/438). `drivers/audit.rs` is the unmodified audit by @xieshubin2020. Its digest covers the search result, including ties and counters, and the generated plan representations and launch instructions. Each row also records the outcome and counters in the clear.
* Eight samples of 220 requests add 1,760 disjoint argument tuples. Seven served earlier design checks. The last set, `hidden`, was sealed before selecting the candidate for final review. We committed to the source tree before evaluating those inputs. Each sample covers all 55 checked-in model directories and all 44 machine files. Across all ten sets this gives 18,939 rows and 13,240 distinct argument tuples. We verified 17,839 control answers twice, splitting the work into 59 and then 89 parts. The final comparison used those agreed control answers, 1,100 fresh control answers, and 18,939 fresh answers from the entry. All timed comparisons ran both versions from scratch. The public replay recomputes every answer on both versions.
* Each 55-session file draws from its associated sample. One live cost model handles ten requests per session. The first request is repeated, seven queries vary the workload or search, and the first is replayed again. These tests exercise state over time. They overlap the samples. The 440 sessions give 4,400 results. The verifier counts how many include a plan. `drivers/session.rs` adapts the output audit and isolates the search call for timing.
* The step driver checks 2,440 outcomes across 220 inputs. It exercises expert popularity, routing, redundant replicas, invalid distributions, invalid tiers and changed precision. It checks errors and infeasibility as well as successful results.
* The historical comparisons include [22 changed results from PR 61](https://github.com/inferphysics/lamport/pull/61#issuecomment-7670893812). All 22 changed digests must be detected. The two accepted trees from PR 438 must agree on the 22 cases and 352 additional records. Those records overlap the main replay.
* The partition driver constructs 12 small examples directly from public model files. For each it checks 15 results, including a cutoff equal to the selected time, either adjacent floating-point value, nonfinite limits, mutations of the cost model, and a return to the original conditions. This checks 132 plans and 48 rejections. `inputs/cutoffs.tsv` marks the single self-contained driver invocation.
* The inventory driver reuses a model while changing public layer indices and compares it to a new model. A discarded version reused stale names in 18 of 30 checks. Another discarded experiment removed assignments for a class with zero service demand. It changed the tier assigned to an expert on layer 38 of public row 6,594 while preserving every counter. Both defective outputs are retained as negative controls.

## Timing method

The measurements use Linux x86-64, the locked dependencies, rustc 1.101.0 (4fe83d837) and LLVM 23.1.8. Each main measurement used two dedicated CPU cores. The additional `three-core.jsonl` comparison and `query-three.tsv` series ran on the same machine with a third dedicated core so that the scheduler could use its wider worker window. The search runs and the external comparison used the same host. The step benchmark ran on that host and a second x86-64 host. The latter also ran the two-core live sessions and the sizing tests. GPU engine and driver versions do not apply.

Run from each Lamport tree. Choose two idle physical cores on your host and keep the same affinity for every launch. An example pair is shown below. Use a fresh Criterion output directory for each launch.

```sh
export RAYON_NUM_THREADS=2 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
cargo bench -p lamport-core --locked --no-run
export CRITERION_HOME="$(mktemp -d)"
taskset -c 0,1 cargo bench -p lamport-core --locked --bench search -- --output-format bencher --noplot
export CRITERION_HOME="$(mktemp -d)"
taskset -c 0,1 cargo bench -p lamport-core --locked --bench step -- --output-format bencher --noplot
```

For search the two orders were ABBA and BAAB. A is the base, B the entry. Step used ABBABAAB on each host. The recorded launches called the binaries directly after building them. Only Criterion samples enter the estimates. In `timing/*.jsonl`, times are total nanoseconds per sample, paired with iteration counts. Linear sampling uses the least-squares slope through the origin. Flat sampling takes the mean of the per-iteration durations. The total is the sum of the three estimates within one launch. The verifier reports inclusive quartiles across launches. The two-core and three-core comparison runs each covered all six permutations of A, B and [the executable revision of PR 473](https://github.com/strongkeep-debug/lamport/commit/653fb1af00743d84dbf0de1510b80a5b66b750d4) with shorter samples.

```sh
export CRITERION_HOME="$(mktemp -d)"
taskset -c 0,1 cargo bench -p lamport-core --locked --bench search -- --noplot --warm-up-time 0.7 --measurement-time 2.5 --sample-size 15
```

`sessions/query-series.tsv` contains the per-call nanoseconds and result hashes for the three stock workloads in fresh processes. Use the same six permutations. For the additional three-core comparison, set affinity to three idle physical cores and use `RAYON_NUM_THREADS=3`. For each process send one line of `inputs/query-series.tsv` to the release example built from `drivers/session.rs`. Each line produces ten results. The seven middle durations are added in order. The [external sizing driver](https://github.com/strongkeep-debug/lamport/blob/c75538c272849d517de4f945d7d54f1b2ff41bc3/experiments/placement_evidence/sweep.py) exercises 88 machine parameters across nine workloads. Use that file unchanged, checking the SHA-256 in the manifest. In each checkout run

```sh
uv sync --locked
uv run --no-sync maturin develop --uv --release --locked
taskset -c 0,1 .venv/bin/python -B /path/to/sweep.py
```

The driver clears the existing whole-plan cache at each boundary. Each line contains the number of points, how many are feasible, the number of distinct times and splits, elapsed milliseconds, and a digest of all sizing rows. `sessions/machines.tsv` prefixes each line with the launch number and arm.

These are local measurements. The maintainers score challenge 9 on their CI runner. No silicon ceiling is assumed. The reference audit and the adapted session driver are distributed under Apache-2.0. See `drivers/audit.LICENSE`.
