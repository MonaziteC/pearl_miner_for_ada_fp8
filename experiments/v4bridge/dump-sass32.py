"""Collect real SASS and resources without hiding tool stderr or blocking engine packaging."""
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

build = Path(sys.argv[1]).resolve()
out = build / "diagnostics"
out.mkdir(parents=True, exist_ok=True)
log = out / "command-log.txt"
log.write_text("", encoding="utf-8")
status = out / "status.txt"
status.write_text("INCOMPLETE: collection started\n", encoding="utf-8")

def locate(name):
    p = Path(os.environ.get("CUDA_PATH", "")) / "bin" / (name + ".exe")
    return str(p) if p.is_file() else shutil.which(name)

def run(argv, target=None):
    label = subprocess.list2cmdline([str(v) for v in argv])
    print("[SASS32] " + label, flush=True)
    with log.open("a", encoding="utf-8") as f:
        f.write("\nCOMMAND " + label + "\n")
    try:
        r = subprocess.run([str(v) for v in argv], stdout=subprocess.PIPE,
                           stderr=subprocess.PIPE, timeout=180, check=False)
        stdout = r.stdout.decode("utf-8", errors="replace")
        stderr = r.stderr.decode("utf-8", errors="replace")
        with log.open("a", encoding="utf-8") as f:
            f.write(f"EXIT {r.returncode}; stdout_bytes={len(r.stdout)}\n{stderr}\n")
        print(f"[SASS32] rc={r.returncode} stdout_bytes={len(r.stdout)} {stderr[:1500]}", flush=True)
        if target is not None:
            target.write_text(stdout, encoding="utf-8")
        return r.returncode, stdout
    except (OSError, subprocess.TimeoutExpired) as e:
        with log.open("a", encoding="utf-8") as f:
            f.write(f"EXECUTION FAILURE: {e}\n")
        print(f"[SASS32] execution failure: {e}", flush=True)
        return 1, ""

cu = locate("cuobjdump")
nd = locate("nvdisasm")
if not cu:
    status.write_text("INCOMPLETE: cuobjdump not found\n", encoding="utf-8")
    sys.exit(1)
run([cu, "--version"])
if nd:
    run([nd, "--version"])

# On Windows the linked CUDA payload DLL may fail extraction despite successful link.
# Try the executable first, then inspect the exact linked objects individually.
objects = [build / (name + ".obj") for name in ("driver38","dispatch38","fallback38","native38","f780")]
def has_sass(s):
    return bool(re.search(r"Function\s*:\s*\S+", s) and re.search(r"/\*[0-9a-fA-F]+\*/", s))
def has_res(s):
    return bool(re.search(r"(REG:|REGISTERS|Resource usage|Function\s)",s,re.I))

def collect(flag, filename, valid):
    rc, s = run([cu, flag, build / "fp8-payload.dll"], out / ("payload-" + filename))
    if rc == 0 and valid(s):
        (out / filename).write_text(s, encoding="utf-8")
        return "executable", []
    ok, missing = [], []
    for p in objects:
        if not p.is_file():
            missing.append(p.name + ": absent")
            continue
        rc, s = run([cu, flag, p], out / (p.stem + "-" + filename))
        if rc == 0 and valid(s):
            ok.append(s)
        else:
            missing.append(p.name + f": rc={rc}, output_invalid={not valid(s)}")
    (out / filename).write_text("\n".join(ok), encoding="utf-8")
    return "objects", missing

sass_source, sass_missing = collect("--dump-sass", "sass.txt", has_sass)
res_source, res_missing = collect("--dump-resource-usage", "resources.txt", has_res)
# Preserve all raw dumps even if only some objects could be inspected.
parser = Path(__file__).resolve().parents[1] / "fp8" / "sass_report32.py"
rc, _ = run([sys.executable, parser, out], out / "parser-log.txt")
complete = not sass_missing and not res_missing and rc == 0
status.write_text(
    ("COMPLETE" if complete else "INCOMPLETE") + "\n" +
    f"SASS source: {sass_source}\nResource source: {res_source}\n" +
    f"SASS missing: {sass_missing}\nResource missing: {res_missing}\nParser exit: {rc}\n" +
    "Static instruction counts, not dynamic measurements.\n", encoding="utf-8")
print("[SASS32] " + status.read_text(encoding="utf-8"), flush=True)
sys.exit(0 if complete else 1)
