# Reproducing the custom Windows comparison

## Inputs and launch

Use the unmodified PolyStrata v0.2.20-poly.16 source release at
`bb3381bda362cfac82dd15ae5ff791f95672f9ce`. Both campaigns used the same production executable,
built locally in SM75 Release mode from this official tag. BUILD.json records
source `local`, engine 0.1.66, architecture 75 and CUDA 13.0. Executable SHA-256
`99c37fa38eeac5e2913df41c9aeb8cfb2d99c98e5ba7dbe8989f1a1162bfaae5`.
No benchmark-specific build or instrumentation. See [identity and checks](./publication-check.json)
for both Swift Qwen4 35B A3B UD IQ4_XS GGUF filenames and hashes, request
and token ID digests, and profile digest. Model repository revision and other
background load were not recorded. No vision inputs. The private starting
expert profile is withheld. Use a single fixed local seed copied anew for
each session. A different seed can change residency and throughput. This
supports procedural replication, without guaranteeing exact output.

Windows 11 Pro 10.0.22631, i7-8700K (6C/12T), 47.9 GiB installed
RAM, NVIDIA 621.47, two SM75 RTX 2060s (6,144 MiB and 170 W limit each),
no CUDA peer access. Verify bus order and adjust indices to match physical
slots. GPU 0 is dedicated Gen3 x16, GPU 1 drives the desktop on Gen3 x4.
Use a dedicated test machine with no other engine or service on the port.
Physical mode bypasses Windows budget protection even on the display GPU.

In a clean PowerShell console, set the following environment variables to
your own absolute paths before using the commands below. POLY_TERMINAL
is the release terminal folder with its Python environment, MODEL_FIRST
is GGUF shard 1 alongside shard 2, TOKENIZER_DIR is the matching tokenizer
and chat template, PROFILE_SEED is an immutable input copy, CUDA_BIN is
the CUDA DLL folder, and RUN_ROOT is an isolated writable folder.
Start in the report directory. Change campaign, round and arm per session.

```powershell
nvidia-smi --query-gpu=index,pci.bus_id,pcie.link.width.current --format=csv
$campaign = 'B1'
$round = 1
$arm = 'A'
$run = Join-Path $env:RUN_ROOT "$campaign-$round-$arm"
$term = $env:POLY_TERMINAL
$env:CUDA_DEVICE_ORDER = 'PCI_BUS_ID'
$env:CUDA_VISIBLE_DEVICES = @{A='0';B='1';C='0,1';D='0'}[$arm]
py -3.12 -B .\session.py $arm $run $term $env:MODEL_FIRST $env:TOKENIZER_DIR $env:PROFILE_SEED $env:CUDA_BIN
if ($LASTEXITCODE) { throw 'Configuration failed' }
Push-Location $term
try {
    & .\.venv\Scripts\python.exe .\serve\server.py --engine strata --config "$run\config.json" --port 8421 --host localhost --ready-file "$run\ready.json"
} finally { Pop-Location }
```

[session.py](./session.py) writes the measured configuration with generic paths.
Start without inherited STRATA overrides. Read-ahead, fast BPE, experimental
swaps, quantization experiments and retries were off. RAM keep was 8 GiB.
The original harness also used `--owner-fd 0` with an owned pipe for graceful
shutdown. The interactive equivalent above uses Ctrl+C after each session.
Verify exit before moving on. The effective engine arguments for A and B were

```text
strata-poly.exe --serve --model <first-shard> --max-context 65536 --kv q8_0 --kv-whole --threads 8 --vram-physical --vram-reserve-mib 256 --mtp-window 4 --draft-cache-boost 4.0 --conversation-cache-mib 0 --expert-profile <session-copy> --conversation-cache-min-free-mib 8192 --trace-events
```

C adds `--layer-split 25` (layers 0–24 then 25–39). D removes only
`--vram-physical` from A. The 256 MiB reserve plus 80 MiB for graphs and
draft gave a logged 336 MiB effective startup reserve. No expert cap.
Confirm attachment by engine PID and GPU bus identity.

## Sessions and requests

- B1 used ABC, BCA, CAB. B2 used AD, DA, AD. Recreate a fresh state and
  profile every time. No concurrent requests, no retries. Engine ready,
  request and shutdown limits were 240, 600 and 120 seconds respectively.
- After ready, allow up to 45 s for two consecutive 2 s intervals each
  below 16 MiB process reads and 20,000 process page faults. Warm up once.
- From another PowerShell console set $run to the same session directory.
  Set $w to each request name in order. Check each before proceeding.
  Save the trace after the last request. Use the expanded W3 body in
  the session directory. The source W3.json uses a placeholder for 40,908
  repetitions of a space followed by "data". All four bodies are synthetic.

```powershell
$base = 'http://localhost:8421/v1'
$w = 'warmup'  # then W1, W2, and only for B1, W3
curl.exe -N --fail --max-time 600 -H 'Content-Type: application/json' --data-binary "@$run\$w.json" "$base/chat/completions" -o "$run\$w.sse"
if ($LASTEXITCODE) { throw 'Stop and retain evidence' }
# Once per session after its final request
curl.exe --fail "$base/trace" -o "$run\trace.json"
```

These commands replay the requests. For the reported timing, the collector
used monotonic time immediately before HTTP submission, the first nonempty
streamed content delta (TTFT) and stream completion (total). Capture those
events with a streaming client for equivalent timing. Engine request_done
rates divide prompt tokens read and generated tokens by their respective
phase durations. Conversation cache disabled, zero reuse required. Expert
state persisted between requests. Temperature 0, top_p 1, thinking off,
seeds 42 for warmup/W1 and 2060131072 for W2/W3. No EOS suppression.

|Body|Input|Cap|Actual|Semantic check|
|---|---:|---:|---:|---|
|[warmup](./warmup.json)|48|16|4|NOVEMBER and natural stop|
|[W1](./W1.json)|159|768|768|At least 20 complete sequential rows with correct hex, value and checksum|
|[W2](./W2.json)|3072|256|256|Records 19, 37, 54, all 15 fields and sum 105065|
|[W3](./W3.json)|40960|256|4|NOVEMBER and natural stop|

W1 and W2 reached their limits. Semantic checks concern the scored portions.
W3 decode is too short for sustained throughput claims. W2 differed from the
modal content in B1 round 2 B and B2 pair 1 A. All planned requests completed.

## Data dictionary and energy

[results.csv](./results.csv) is in execution order. Session fields repeat across
workloads. Blank means unavailable. Rates are tokens/s or unit fractions
for acceptance and hits. Steps are inferred as generated minus accepted.
CPU-served experts and staged batch counts are miss proxies. HtoD counts bytes
reported by the engine, excluding unmeasured DtoH. CPU time is service ms.
Initial count and rounded GiB are from load, post-warm values from cache
resize messages where present. Session peaks are sampled GPU usage and engine
RSS. B2 request peaks, minimum free and median decode W come from device
samples. Fault delta spans first to last in-request process sample. No
direct GPU eviction measurement. Output digests cover response content.

Sampled GPU power at approximately 1 Hz, summed active cards for C, then
integrated trapezoids between in-request samples. Required at least three
samples, maximum gap 2.5 s and at least 50% duration coverage. No endpoint
extrapolation, idle subtraction or host energy. Inspect covered_s relative
to end_to_end_ms. Sampling can miss transients and undercount energy,
especially for shorter requests. Small energy differences are uncertain.

## Medians [minimum, maximum]

|Study|Arm|Work|n|Prefill tok/s|Decode tok/s|TTFT ms|Total ms|GPU J|
|---|---|---|---:|---:|---:|---:|---:|---:|
|B1|A|W1|3|195.212 [194.289, 197.685]|76.605 [76.047, 77.204]|859 [844, 890]|10875 [10828, 10938]|1016.06 [937.012, 1060.19]|
|B1|B|W1|3|98.873 [81.629, 103.939]|56.557 [56.521, 56.903]|1688 [1579, 1969]|15266 [15157, 15469]|742.971 [683.732, 748.982]|
|B1|C|W1|3|175.07 [174.624, 175.621]|78.664 [75.123, 78.727]|922 [922, 937]|10703 [10672, 11141]|1033.56 [1011.34, 1145.75]|
|B1|A|W2|3|403.902 [403.69, 404.336]|8.187 [7.766, 9.105]|7610 [7609, 7625]|38891 [35719, 40578]|2810.37 [2689.1, 2881.69]|
|B1|B|W2|3|105.967 [105.93, 106.643]|31.538 [30.898, 32.531]|29000 [28812, 29000]|37125 [36687, 37282]|1460.64 [1458.68, 1474.37]|
|B1|C|W2|3|397.35 [396.145, 398.022]|59.544 [59.335, 60.81]|7984 [7969, 8016]|12281 [12187, 12328]|1168.94 [1150.57, 1246.8]|
|B1|A|W3|3|667.132 [667.104, 667.827]|56.81 [46.806, 63.847]|61844 [61453, 61891]|61906 [61531, 61938]|8265.94 [8044.98, 8270.19]|
|B1|B|W3|3|179.066 [178.907, 438.818]|42.017 [41.52, 42.708]|228797 [93406, 229000]|228891 [93500, 229078]|9822.48 [5093.74, 9874.8]|
|B1|C|W3|3|728.87 [726.772, 730.571]|25.052 [19.934, 33.936]|56328 [56219, 56516]|56437 [56375, 56703]|6740.34 [6553.08, 6770.42]|
|B2|A|W1|3|194.836 [194.598, 196.755]|76.878 [76.807, 76.903]|844 [843, 844]|10829 [10828, 10860]|1040.42 [940.361, 1045.08]|
|B2|D|W1|3|192.625 [189.541, 193.723]|70.321 [70.129, 70.332]|844 [844, 859]|11766 [11765, 11781]|1116.26 [1010.51, 1139.3]|
|B2|A|W2|3|407.988 [403.864, 408.133]|7.492 [7.361, 8.733]|7547 [7531, 7625]|41719 [36844, 42390]|2811.02 [2529.01, 3015.1]|
|B2|D|W2|3|545.645 [543.664, 550.939]|36.514 [35.589, 36.653]|5656 [5594, 5656]|12640 [12594, 12844]|1286.56 [1200.55, 1327.74]|

## Selected engine log lines

C GPU 0 startup probes varied from 3.3 to 12.9 GB/s. These short probes are not steady-state bandwidth measurements. Labels give study, round or pair and arm.

```text
B1 1A
strata-poly: STRATA_POLY_TRIM_STACK: PCIe H2D probe 12.8 GB/s -> expert swaps 16 (base 64)
strata-poly: loaded in 44.3 s; 1296 of 10496 routed experts in VRAM (2.1 GiB), 8 CPU threads
strata-poly: the expert cache 1297 -> 1426 experts (2.27 GiB) for the VRAM free now, 254 MiB left
strata-poly: the engine ends (exit code 0)
B1 1B
strata-poly: STRATA_POLY_TRIM_STACK: PCIe H2D probe 3.0 GB/s -> expert swaps 8 (base 64)
strata-poly: loaded in 43.7 s; 1079 of 10496 routed experts in VRAM (1.7 GiB), 8 CPU threads
strata-poly: the expert cache 1081 -> 1156 experts (1.84 GiB) for the VRAM free now, 248 MiB left
strata-poly: the engine ends (exit code 0)
B1 1C
strata-poly: STRATA_POLY_TRIM_STACK: PCIe H2D probe 3.3 GB/s -> expert swaps 8 (base 64)
strata-poly: STRATA_POLY_TRIM_STACK: PCIe H2D probe 0.8 GB/s -> expert swaps 8 (base 64)
strata-poly: loaded in 40.2 s; 3055 of 10496 routed experts in VRAM (4.9 GiB), 8 CPU threads
strata-poly: the engine ends (exit code 0)
B1 2B
strata-poly: STRATA_POLY_TRIM_STACK: PCIe H2D probe 3.1 GB/s -> expert swaps 8 (base 64)
strata-poly: loaded in 44.2 s; 1111 of 10496 routed experts in VRAM (1.8 GiB), 8 CPU threads
strata-poly: the expert cache 1113 -> 1208 experts (1.92 GiB) for the VRAM free now, 251 MiB left
strata-poly: the engine ends (exit code 0)
B1 2C
strata-poly: STRATA_POLY_TRIM_STACK: PCIe H2D probe 12.9 GB/s -> expert swaps 16 (base 64)
strata-poly: STRATA_POLY_TRIM_STACK: PCIe H2D probe 0.8 GB/s -> expert swaps 8 (base 64)
strata-poly: loaded in 23.5 s; 3109 of 10496 routed experts in VRAM (5.0 GiB), 8 CPU threads
strata-poly: the engine ends (exit code 0)
B1 2A
strata-poly: STRATA_POLY_TRIM_STACK: PCIe H2D probe 12.5 GB/s -> expert swaps 16 (base 64)
strata-poly: loaded in 43.0 s; 1296 of 10496 routed experts in VRAM (2.1 GiB), 8 CPU threads
strata-poly: the expert cache 1297 -> 1426 experts (2.27 GiB) for the VRAM free now, 254 MiB left
strata-poly: the engine ends (exit code 0)
B1 3C
strata-poly: STRATA_POLY_TRIM_STACK: PCIe H2D probe 12.8 GB/s -> expert swaps 16 (base 64)
strata-poly: STRATA_POLY_TRIM_STACK: PCIe H2D probe 0.8 GB/s -> expert swaps 8 (base 64)
strata-poly: loaded in 21.7 s; 3147 of 10496 routed experts in VRAM (5.0 GiB), 8 CPU threads
strata-poly: the engine ends (exit code 0)
B1 3A
strata-poly: STRATA_POLY_TRIM_STACK: PCIe H2D probe 12.8 GB/s -> expert swaps 16 (base 64)
strata-poly: loaded in 43.3 s; 1296 of 10496 routed experts in VRAM (2.1 GiB), 8 CPU threads
strata-poly: the expert cache 1297 -> 1426 experts (2.27 GiB) for the VRAM free now, 254 MiB left
strata-poly: the engine ends (exit code 0)
B1 3B
strata-poly: STRATA_POLY_TRIM_STACK: PCIe H2D probe 3.0 GB/s -> expert swaps 8 (base 64)
strata-poly: loaded in 43.1 s; 1203 of 10496 routed experts in VRAM (1.9 GiB), 8 CPU threads
strata-poly: the expert cache 1205 -> 1247 experts (1.98 GiB) for the VRAM free now, 255 MiB left
strata-poly: the engine ends (exit code 0)
B2 1A
strata-poly: STRATA_POLY_TRIM_STACK: PCIe H2D probe 12.7 GB/s -> expert swaps 16 (base 64)
strata-poly: loaded in 43.6 s; 1296 of 10496 routed experts in VRAM (2.1 GiB), 8 CPU threads
strata-poly: the expert cache 1297 -> 1426 experts (2.27 GiB) for the VRAM free now, 254 MiB left
strata-poly: the engine ends (exit code 0)
B2 1D
strata-poly: STRATA_POLY_TRIM_STACK: PCIe H2D probe 12.9 GB/s -> expert swaps 16 (base 64)
strata-poly: loaded in 44.5 s; 903 of 10496 routed experts in VRAM (1.4 GiB), 8 CPU threads
strata-poly: the expert cache 904 -> 943 experts (1.50 GiB) for the VRAM free now, 273 MiB left
strata-poly: the engine ends (exit code 0)
B2 2D
strata-poly: STRATA_POLY_TRIM_STACK: PCIe H2D probe 12.8 GB/s -> expert swaps 16 (base 64)
strata-poly: loaded in 44.3 s; 903 of 10496 routed experts in VRAM (1.4 GiB), 8 CPU threads
strata-poly: the expert cache 904 -> 943 experts (1.50 GiB) for the VRAM free now, 273 MiB left
strata-poly: the engine ends (exit code 0)
B2 2A
strata-poly: STRATA_POLY_TRIM_STACK: PCIe H2D probe 12.8 GB/s -> expert swaps 16 (base 64)
strata-poly: loaded in 43.1 s; 1296 of 10496 routed experts in VRAM (2.1 GiB), 8 CPU threads
strata-poly: the expert cache 1297 -> 1426 experts (2.27 GiB) for the VRAM free now, 254 MiB left
strata-poly: the engine ends (exit code 0)
B2 3A
strata-poly: STRATA_POLY_TRIM_STACK: PCIe H2D probe 12.8 GB/s -> expert swaps 16 (base 64)
strata-poly: loaded in 42.7 s; 1296 of 10496 routed experts in VRAM (2.1 GiB), 8 CPU threads
strata-poly: the expert cache 1297 -> 1426 experts (2.27 GiB) for the VRAM free now, 254 MiB left
strata-poly: the engine ends (exit code 0)
B2 3D
strata-poly: STRATA_POLY_TRIM_STACK: PCIe H2D probe 12.8 GB/s -> expert swaps 16 (base 64)
strata-poly: loaded in 44.2 s; 903 of 10496 routed experts in VRAM (1.4 GiB), 8 CPU threads
strata-poly: the expert cache 904 -> 943 experts (1.50 GiB) for the VRAM free now, 273 MiB left
strata-poly: the engine ends (exit code 0)
```
