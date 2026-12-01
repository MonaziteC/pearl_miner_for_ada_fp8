"""Static instruction inventory, not executed cycles."""
import csv, re, sys
from pathlib import Path
from collections import Counter
out = Path(sys.argv[1])
arch, name, rows, counts = "unknown", None, [], Counter()
def flush():
    if name is not None and counts: rows.append((arch, name, counts.copy()))
for line in (out/"sass.txt").read_text(encoding="utf-8-sig",errors="replace").splitlines():
    m = re.search(r"\barch\s*=\s*(sm_\d+)",line)
    if m:
        flush(); name=None; counts.clear(); arch=m.group(1); continue
    m = re.search(r"Function\s*:\s*(\S+)",line)
    if m:
        flush(); name=m.group(1); counts.clear(); continue
    m = re.search(r"/\*[0-9a-fA-F]+\*/\s*(?:@!?[A-Z0-9]+\s+)?([A-Z][A-Z0-9.]+)\b[^;]*;",line)
    if m and name: counts[m.group(1).split(".")[0]]+=1
flush()
if not rows: raise SystemExit("no SASS function instructions parsed")
ops = sorted({k for _,_,c in rows for k in c})
with (out/"sass-counts.csv").open("w",newline="",encoding="utf-8") as f:
    w=csv.writer(f);w.writerow(["arch","function","static_total"]+ops)
    for arch,name,c in rows:w.writerow([arch,name,sum(c.values())]+[c[k] for k in ops])
with (out/"sass-summary.txt").open("w",encoding="utf-8") as f:
    f.write("STATIC COUNTS ONLY; not dynamic instructions or timing.\n")
    for arch,name,c in rows:
        if any(k in name for k in ("ada_scan22","ada_scan32","ada_scan35","ada_scan36","ada_scan37","ada_scan38_sparse7","sparse_encode","sparse_encode","adj_mma8","asym_adj_mma8","ada_fused31","lab31_replay","ada_hybrid30")):
            f.write(f"{arch} {name} total={sum(c.values())} "+ " ".join(f"{k}={v}" for k,v in c.most_common())+"\n")
print("[SASS32] functions",len(rows),"opcode_classes",len(ops))
