"""Release gate against the exact linked Windows payload, without CUDA launches."""
import ctypes
import hashlib
import json
import os
from pathlib import Path
import re
import struct
import subprocess

dist = Path("build/dist")
audit = Path("build/audit")
dll = dist / "fp8-payload.dll"
commit = "0c6afcf9ee486d81b2a2eba54cb0045deb0f8b11"
tree = "6d8cf714e2b365dc8f67f4cf029d5772da950b4e"
host_release = "cc34b77a9e154c1d44bab64d23879c7edca8c8b5"

def require(ok, error):
    if not ok:
        raise SystemExit(error)

def run(filename, *args):
    proc = subprocess.run([str(x) for x in args], capture_output=True, timeout=180)
    raw = proc.stdout.decode("utf-8", "replace")
    (audit / filename).write_text(raw, encoding="utf-8")
    if proc.stderr:
        (audit / (filename + ".stderr.txt")).write_bytes(proc.stderr)
    require(proc.returncode == 0, f"{args[0]} failed for {filename}: {proc.returncode}")
    return raw

digest = hashlib.sha256(dll.read_bytes()).hexdigest()
image = dll.read_bytes()
require(image[:2] == b"MZ", "not a PE image")
pe = struct.unpack_from("<I", image, 0x3C)[0]
magic, machine = struct.unpack_from("<4sH", image, pe)
characteristics = struct.unpack_from("<H", image, pe + 22)[0]
require(magic == b"PE\0\0" and machine == 0x8664 and (characteristics & 0x2000), "not a Windows x64 DLL")
exports = run("payload-exports.txt", "dumpbin", "/nologo", "/exports", dll)
dll_api = ctypes.CDLL(str(dll.resolve()))
for name in ("pm_payload_abi_version", "pm_payload_algorithm_version", "pm_payload_run"):
    require(re.search(r"(?m)\b" + re.escape(name) + r"\s*$", exports) is not None, f"missing DLL export {name}")
    require(getattr(dll_api, name, None) is not None, f"unloadable DLL export {name}")
for name, value in (("pm_payload_abi_version", 1), ("pm_payload_algorithm_version", 62)):
    fn = getattr(dll_api, name)
    fn.argtypes = []
    fn.restype = ctypes.c_uint
    require(fn() == value, f"wrong {name}")

elfs = run("payload-cubins.txt", "cuobjdump", "--list-elf", dll)
arch_files = set(re.findall(r"sm_([0-9]+[a-z]*)", elfs))
require(arch_files == {"89"}, f"final DLL GPU target inventory: {arch_files}")
resources = run("payload-resources.txt", "cuobjdump", "--dump-resource-usage", dll)
sass = run("payload-sass.txt", "cuobjdump", "--dump-sass", dll)
require(set(re.findall(r"(?m)^[ \t]*arch[ \t]*=[ \t]*sm_([0-9]+[a-z]*)", resources)) == {"89"}, "unexpected resource target")
# Names include the *last* C++ bool template argument: 0=unchanged Mode18, 1=Split33.
stem = "_Z10ada_scan32ILi4ELi2ELi18ELb0ELi6ELb0ELin1ELb0ELb"
summary = {}
linked_code = {}
for label, bit in (("MODE18", "0"), ("SPLIT33", "1")):
    prefix = re.escape(stem + bit + "EE")
    r = re.findall(r"(?m)^\s*Function\s*(?::|\s)\s*(" + prefix +
                   r"[^:\s]*)\s*:?\s*\n([^\n]*)", resources)
    require(len(r) == 1, f"{label}: missing/unexpected duplicate final resource symbol")
    symbol, row = r[0]
    fields = {k: int(v) for k, v in re.findall(r"(REG|STACK|LOCAL|SHARED):\s*(\d+)", row)}
    require(set(fields) == {"REG","STACK","LOCAL","SHARED"} and fields["REG"] <= 80 and
            fields["STACK"] == fields["LOCAL"] == 0 and fields["SHARED"] <= 30208,
            f"{label}: final resource envelope exceeded/missing: {fields}")
    blocks = re.split(r"(?m)^\s*Function\s*:\s*", sass)
    matches = [p[2] for s in blocks if (p := s.partition("\n"))[1] and p[0].strip().rstrip(":") == symbol]
    require(len(matches) == 1, f"{label}: missing final SM89 SASS")
    body = matches[0]
    require(re.search(r"/\*[a-fA-F0-9]{4,}\*/", body) is not None and
            re.search(r"\b(?:LDL|STL)(?:[.\s])", body) is None,
            f"{label}: missing native opcodes or local memory op")
    linked_code[label] = body
    # Ada lowers cvt.rz.f32.u32 to I2FP, not the older I2F mnemonic.
    rtz = len(re.findall(r"\bI2FP\.F32\.U32\.RZ\b", body))
    require((rtz > 0) == (bit == "1"), f"{label}: wrong unsigned RTZ opcode inventory: {rtz}")
    summary[label] = {"symbol": symbol, **fields, "i2f_rz": rtz}
require(linked_code["MODE18"] != linked_code["SPLIT33"], "kernel bodies both identical")
info = {
    "payload": "fp8-payload.dll", "payload_sha256": digest, "payload_abi": 1,
    "payload_algorithm": 62, "resident_pipe": 1, "target": "Windows x64 / sm_89",
    "source_commit": commit, "source_tree": tree, "workflow_commit": os.environ["GITHUB_SHA"],
    "run_id": os.environ["GITHUB_RUN_ID"], "host_release_unchanged": host_release,
    "shipped_host_executables": 0, "gpu_execution_ci": False, "pool_access_ci": False,
    "production_admission": "Existing V60 MODE18 exact fallback; new Split33 allowed only after the on-device exactness and real-job A/B gate",
    "kernels": summary
}
manifest = json.dumps(info, indent=2, sort_keys=True) + "\n"
(dist / "payload-manifest.json").write_text(manifest, encoding="utf-8")
(audit / "payload-manifest.json").write_text(manifest, encoding="utf-8")
(dist / "SHA256SUMS.txt").write_text(digest + "  fp8-payload.dll\n", encoding="ascii")
(audit / "source-and-workflow.txt").write_text(
    f"source_commit={commit}\nsource_tree={tree}\nworkflow_commit={os.environ['GITHUB_SHA']}\n",
    encoding="ascii")
(audit / "SHA256SUMS.txt").write_text("\n".join(
    f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.name}" for p in sorted(audit.iterdir())
    if p.is_file() and p.name != "SHA256SUMS.txt") + "\n", encoding="ascii")
print("[V62_DLL] exact source, SM89 only, x64, ABI1, VERSION62, both SASS and zero stack/local PASS")
