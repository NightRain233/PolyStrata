"""Prepare a fresh config and synthetic bodies only. Does not launch anything."""
from pathlib import Path
import hashlib
import json
import shutil
import sys

here = Path(__file__).resolve().parent
arm, dest, terminal, model, tokenizer, seed, cuda = sys.argv[1:]
if arm not in ("A","B","C","D"):
    raise ValueError(arm)
dest, terminal, model, tokenizer, seed, cuda = [
    Path(s).resolve() for s in (dest,terminal,model,tokenizer,seed,cuda)]
dest.mkdir(parents=True, exist_ok=False)
profile = dest / "expert-profile.txt"
shutil.copyfile(seed, profile)
cfg = {'args': ['--model',
          '{model}',
          '--max-context',
          '65536',
          '--kv',
          'q8_0',
          '--kv-whole',
          '--threads',
          '8',
          '--vram-physical',
          '--vram-reserve-mib',
          '256',
          '--mtp-window',
          '4',
          '--draft-cache-boost',
          '4.0',
          '--conversation-cache-mib',
          '0',
          '--expert-profile',
          '{profile}'],
 'model_name': 'swift-qwen4-35b-a3b-ud-iq4_xs',
 'display_name': 'Swift Qwen4-35B-A3B UD-IQ4_XS',
 'arch': 'qwen4exp',
 'port': 8421,
 'gpus_asked': True,
 'fit_max_tokens': True,
 'aliases': 'swift-qwen4-35b-a3b-ud-iq4_xs',
 'env': {'STRATA_FAST_BPE': '0',
         'STRATA_TRACE_EVENTS': '1',
         'STRATA_TRACE_STAGE_EXPERTS': '0',
         'STRATA_TRACE_CACHE_PRESSURE': '0',
         'STRATA_POLY_EARLY_TRUNK_SWAPS': '0',
         'STRATA_QUANT_IQ4XS_X4_V2': '0',
         'STRATA_QUANT_IQ4XS_X4_PREFETCH': '0',
         'STRATA_READ_AHEAD': '0',
         'STRATA_RAM_KEEP_GIB': '8',
         'STRATA_START_RETRIES': '0'},
 'user_args': [],
 'backend': 'cuda',
 'gpu_order': 'as_given',
 'drafting': 'mtp',
 'trace_events': True,
 'draft_costs': False,
 'effort_position': 'start'}
cfg.update(exe=str(terminal/"engine-poly"/"strata-poly.exe"),
           cwd=str(dest), log=str(dest/"engine.log"), tokenizer=str(tokenizer),
           lib_dirs=[str(cuda)], host="localhost",
           gpu={"A":[0],"B":[1],"C":[0,1],"D":[0]}[arm])
if arm == "C":
    cfg.update(layer_split="25",gpu_roles={"1":"main","0":"helper"})
if arm == "D":
    cfg["args"].remove("--vram-physical")
cfg["args"] = [x.format(model=model,profile=profile) for x in cfg["args"]]
cfg["args_written"] = cfg["args"].copy()
(dest/"config.json").write_text(json.dumps(cfg,indent=2),encoding="utf-8")
meta = json.loads((here/"publication-check.json").read_text(encoding="utf-8"))
for key, pin in meta["fixtures"].items():
    body = (here/(key+".json")).read_bytes().replace(b"<PADDING>", b" data"*40908)
    if hashlib.sha256(body).hexdigest() != pin["request_sha256"]:
        raise ValueError(key)
    (dest/(key+".json")).write_bytes(body)
