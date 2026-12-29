# Can a nonbinding sequence limit change the KV budget?

This is the protocol for a single-card comparison at Lamport
[`e6535a1`](https://github.com/inferphysics/lamport/tree/e6535a18967ae875fec657625ce18e4135c2bd97).
The responsible entrant is @AutoclickerI. OpenAI Codex is conducting the experiment
with DeepSeek assisting in review. All prompts are synthetic.

## Device and intervention

Use a single RTX 3090, 24 GiB, 350 W limit, driver 595.91.07, vLLM 0.34.0,
PyTorch 2.14.0+cu130 and the BF16 [Qwen3-4B checkpoint](https://huggingface.co/Qwen/Qwen3-4B/tree/1cfa9a7208912126459214e8b04321603b3df60c).
Use Lamport's shipped `rtx3090-bf16-1` description. The public calibration index
has no matching entry, so label the plan uncalibrated. The pilot and study use
the same model, hardware, engine and memory settings. Private deployment details
will be omitted. Device telemetry is filtered to this one GPU.

**P** is the engine launch exported by Lamport. **D** comes from
`bench.baseline_launch(P)`. Both use tensor parallelism 1, max model length
8,192, BF16 weights and KV, GPU memory fraction 0.90 and 16 clients.
P adds exactly `--max-num-seqs 16`. The 16 closed-loop clients cannot offer
17 simultaneous requests. A cap can still affect warm-up shapes and the
memory left for KV after the engine starts.

## Capacity-only pilot

Use a 1,024-token planning context. Start fresh engines in DP and PD order.
On each start, request two eight-token continuations to check service readiness.
Exclude pilot rates from all workload selection and scoring. Read the final
extended KV capacity in tokens and blocks from the startup log.

| Order | D tokens | P tokens | D blocks | P blocks |
|---|---:|---:|---:|---:|
| DP | 89,600 | 94,208 | 1,400 | 1,472 |
| PD | 89,600 | 94,208 | 1,400 | 1,472 |

The block size is 64 tokens. The sequence cap increased reported capacity
by 72 blocks, or 4,608 tokens. This is a capacity observation only.

For disjoint capacity ranges let `lo` be the larger reading for the smaller
arm and `hi` the smaller reading for the larger arm. Round the capacity midpoint
per client down to a whole block and cap it at 6,144 tokens. With 16 clients
and 128 output tokens the candidate length is 5,696. Use that length only
if `16 * (length - 128) > lo` and `16 * length <= hi - 16 * 64`.
Otherwise use 4,096 tokens, including the output.

Here the first condition fails. The prompts would use 89,088 tokens, leaving
512 tokens below the smaller budget. The fixed workload therefore has
**3,968 input and 128 output tokens**. Even full overlap fits below both
budgets. Expect little capacity pressure. This workload cannot establish the
effect of crossing a KV admission boundary.

## Scoring and controls

Use Lamport's standard synthetic token generator, the same seed for each arm,
a fresh engine for each arm and a warm on-disk compilation cache. Include
96 requests per arm. Exclude the first 16 by index per the standard client,
so warm-up requests can overlap measured requests. Verify 80 records per arm,
128 generated tokens per record, equal lengths, matching server options and
a recomputable summary. Reject malformed results. Preserve and count incomplete
attempts. Discard an entire interrupted pair and restart it from the first arm
on the same physical GPU with the same seed. Stop on another GPU client.

| Purpose | Order | Seeds in order |
|---|---|---|
| Primary, then repeat | DP, PD, PD, DP | 310301, 310302, 310303, 310304 |
| Sham comparison | DD | 310305 |
| Short prompt, 512 input | DP, PD | 310311, 310312 |
| Same block budget | DP, PD | 310321, 310322 |
| Reserved confirmation | PD, DP | 310401, 310402 |

The primary score is the first complete valid DP pair with seed 310301.
Apply the official scorer to it. Keep every complete result including losses.
For the equal-budget diagnostic, request 1,384 blocks in both arms (the
minimum pilot capacity minus one block per client). Check the effective
block count and mark the control unsupported if it is ignored. The sham
uses the second D divided by the first D. For all other pairs report P/D
regardless of execution order. Keep the final two pairs sealed until the
analysis and settings are fixed.

Report the raw ratios, order effects, the geometric mean across independent
paired launches and the two confirmation results separately. The built-in
bootstrap covers within-run windows. It cannot estimate launch-to-launch
variation. Inspect server request counts, preemptions, prefix hits and KV usage.
A sampled peak is a lower bound. No latency or throughput result is assumed.
