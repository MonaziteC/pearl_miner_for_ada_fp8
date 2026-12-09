#!/usr/bin/env python3
"""Reject a V69 DLL unless the exact B DMA and candidate-only resource gates survive the final SM89 link."""
import argparse
import collections
import re
import subprocess

p=argparse.ArgumentParser()
p.add_argument("binary")
p.add_argument("--cuobjdump", default="cuobjdump")
a=p.parse_args()
def dump(flag):
    return subprocess.check_output([a.cuobjdump, flag, a.binary], text=True, errors="replace")
res,sass=dump("--dump-resource-usage"),dump("--dump-sass")
prefix=r"ada_scan32ILi4ELi2ELi18ELb0ELi6ELb0ELin1ELb0ELb1ELb1ELb0ELb"
needles={"control":prefix+"0EE","bdma":prefix.replace("ada_scan32","ada_scan32_b_dma")+"1EE","pack_control":"xplane64_pack", "pack_records":"xplane68_pack","pack_b":"xplane69_b_pack"}
def pick(text,tag):
    out=[]
    for image in re.split(r"(?m)(?=^Fatbin elf code:)",text):
        if not re.search(r"(?m)^arch = sm_89\s*$",image):continue
        hs=list(re.finditer(r"(?m)^\s*Function(?:\s+:\s+(\w+)|\s+(\w+):)[ \t]*$",image))
        for k,h in enumerate(hs):
            sym=h.group(1) or h.group(2)
            if re.search(needles[tag],sym):
                out.append(image[h.end():hs[k+1].start() if k+1<len(hs) else len(image)])
    assert len(out)==1,(tag,"unique SM89 symbol",len(out))
    return out[0]
def opcodes(section):
    return re.findall(r"(?m)^\s*/\*[0-9a-f]+\*/\s+(?:@!?U?P\d\s+)?([\w.]+)\s+[^;]*;",section)
counts={}
for tag in needles:
    sizes={k:int(v) for k,v in re.findall(r"\b(REG|STACK|SHARED|LOCAL):(\d+)",pick(res,tag))}
    assert sizes.keys()>={"REG","STACK","SHARED","LOCAL"},(tag,sizes)
    assert sizes["STACK"]==sizes["LOCAL"]==0 and sizes["REG"]<=80 and sizes["SHARED"]<=29184,(tag,sizes)
    section=pick(sass,tag)
    assert not re.search(r"\b(?:LDL|STL)\b",section),(tag,"local memory")
    if tag.startswith("pack"):
        print(f"V69_NATIVE {tag} {sizes} PASS")
        continue
    v=opcodes(section)
    barriers=[i for i,n in enumerate(v) if n.startswith("BAR.SYNC")]
    assert len(barriers)==3,(tag,barriers)
    async_sites=sum(n.startswith("LDGSTS") for n in v[barriers[0]:barriers[1]])
    assert (async_sites==1 if tag=="control" else async_sites>=3),(tag,"control metadata plus new direct B raw and coefficient ingress",async_sites)
    body=v[barriers[1]+1:barriers[2]]
    c=collections.Counter(body);counts[tag]=c
    assert sum(num for op,num in c.items() if op.startswith("IMMA."))==20,(tag,"20 IMMA")
    assert c["I2FP.F32.U32.RZ"]==16,(tag,"16 exact unsigned RTZ")
    assert c["LDS.U8"]==32,(tag,"all raw residue load sites")
    assert sizes["SHARED"]==29184,(tag,"unchanged on-chip footprint",sizes)
    print(f"V69_NATIVE {tag} {sizes} body={len(body)} scalar_lds={c['LDS']} vector_lds={c['LDS.128']} PASS")
def LDS(c):
    return sum(n for o,n in c.items() if re.fullmatch(r"LDS(?:\.(?:64|128))?",o))
assert counts["control"]["LDS.128"]==0 and counts["bdma"]["LDS.128"]==24,counts
print("V69_NATIVE B async, narrow-record exact replay, resources, layout and unmodified carry gates PASS")
