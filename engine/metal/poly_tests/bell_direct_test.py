"""STRATA_METAL_BELL_DIRECT=1 on a tiny model with half its experts in VRAM and --defer-rank 0: calls that are not
recorded whole (--no-graphs) ring the doorbell in chunks and give the tokens of the recorded pass and of the host
path (STRATA_METAL_BELL=0), for any chunk size, alone and in a --batch; it stays off without the variable, without
--defer-rank and with BasinKV."""
import os
import subprocess
import sys

exe, model = sys.argv[1:3]
extra = sys.argv[3:]
NOTE = "STRATA_METAL_BELL_DIRECT=1"
PARTIAL = {"STRATA_GPU_EXPERTS": "4", "STRATA_FREEZE_EXPERTS": "1"}


def run(*flags, env=None):
    e = {k: v for k, v in os.environ.items()
         if k not in ("STRATA_METAL_BELL_DIRECT", "STRATA_METAL_BELL", "STRATA_METAL_BELL_CHUNK")}
    e.update(PARTIAL)
    e.update(env or {})
    r = subprocess.run([exe, "--model", model, "--tokens", "1,2,3,4,5,6,7,8,9,10,11", "--max-new", "16",
                        "--max-context", "128", "--prompt-batch", "32", "--threads", "2", *extra, *flags],
                       capture_output=True, text=True, timeout=120, env=e)
    assert r.returncode == 0, f"rc={r.returncode} {flags} {env}\n{r.stderr}"
    lines = r.stdout.strip().splitlines()
    return (lines[0] if lines else ""), r.stderr


DEFER = ("--defer-rank", "0")
recorded, err = run(*DEFER)
assert NOTE not in err
host, _ = run(*DEFER, env={"STRATA_METAL_BELL": "0"})
assert recorded == host, f"recorded {recorded} != host {host}"
# off: the variable unset or 0 prints nothing
for env in (None, {"STRATA_METAL_BELL_DIRECT": "0"}):
    _, err = run("--no-graphs", *DEFER, env=env)
    assert NOTE not in err, err
for chunk in (None, "1", "3", "0"):
    env = {"STRATA_METAL_BELL_DIRECT": "1"}
    if chunk is not None:
        env["STRATA_METAL_BELL_CHUNK"] = chunk
    out, err = run("--no-graphs", *DEFER, env=env)
    assert NOTE in err, f"chunk {chunk}: the direct path did not run\n{err}"
    assert out == recorded, f"chunk {chunk}: {out} != {recorded}"
# a batch's steps: every sequence gives its answer alone
_, err = run("--no-graphs", *DEFER, "--batch", "2", "--check-batch", "2", "--check-stagger",
             env={"STRATA_METAL_BELL_DIRECT": "1"})
assert NOTE in err and err.count(" tokens as on its own") == 2, err
# not without --defer-rank, nor with BasinKV
_, err = run("--no-graphs", env={"STRATA_METAL_BELL_DIRECT": "1"})
assert NOTE not in err, err
bkv = ("--basinkv", "--basinkv-resident", "256")
off, _ = run("--no-graphs", *DEFER, *bkv)
out, err = run("--no-graphs", *DEFER, *bkv, env={"STRATA_METAL_BELL_DIRECT": "1"})
assert NOTE not in err and out == off, (out, off, err)
print("bell_direct_test: ok")
