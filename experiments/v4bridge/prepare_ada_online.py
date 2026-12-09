#!/usr/bin/env python3
"""Install the narrow online adapter into the exact V75 cert-v4 verifier checkout."""
from pathlib import Path
import shutil
import subprocess
import sys

PIN = "c205b5e5737f4ba5a82b37464a9b46d1860519a9"
if len(sys.argv) != 2:
    raise SystemExit("usage: prepare_ada_online.py OFFICIAL_CHECKOUT")
root = Path(sys.argv[1]).resolve()
bridge = Path(__file__).resolve().parent
head = subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip()
if head != PIN:
    raise SystemExit(f"cert-v4 source pin mismatch: {head}")
verify = root / "zk-pow/src/v4/api/verify.rs"
parent = verify.parent
canonical = subprocess.check_output(["git", "-C", str(root), "show", "HEAD:zk-pow/src/v4/api/verify.rs"])
suffix = b'\n#[path = "ada_online_support.rs"]\npub mod ada_online_support;\n'
if verify.read_bytes() not in (canonical, canonical + suffix):
    raise SystemExit("official verifier source has unrelated changes")
verify.write_bytes(canonical + suffix)
shutil.copyfile(bridge / "ada_online_support.rs", parent / "ada_online_support.rs")
dest = root / "zk-pow/examples/pearl_ada_online.rs"
dest.parent.mkdir(parents=True, exist_ok=True)
shutil.copyfile(bridge / "ada_online_cli.rs", dest)
console = dest.parent / "ada_online_console"
console.mkdir(exist_ok=True)
shutil.copyfile(bridge / "ada_online_console.rs", console / "mod.rs")

pipeline = dest.parent / "ada_online_pipeline"
pipeline.mkdir(exist_ok=True)
shutil.copyfile(bridge / "ada_online_pipeline.rs", pipeline / "run.rs")
shutil.copyfile(bridge / "ada_pipeline_state.rs", pipeline / "state.rs")
shutil.copyfile(bridge / "ada_pipeline_abba.rs", pipeline / "abba.rs")
