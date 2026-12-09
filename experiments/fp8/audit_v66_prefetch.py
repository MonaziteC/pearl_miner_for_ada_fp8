#!/usr/bin/env python3
"""Strict matched resources and instructions from a linked candidate or sm89 obj."""
import argparse
import re
import subprocess

cli = argparse.ArgumentParser()
cli.add_argument("binary")
cli.add_argument("--cuobjdump", default="cuobjdump")
a = cli.parse_args()
def dump(flag):
    return subprocess.check_output([a.cuobjdump, flag, a.binary], text=True, errors="replace")
res, sass = dump("--dump-resource-usage"), dump("--dump-sass")
keys = {
 "mode18": re.compile(r"ada_scan32ILi4ELi2ELi18ELb0ELi6ELb0ELin1ELb0ELb0ELb0ELb0EE"),
 "xplane64": re.compile(r"ada_scan32ILi4ELi2ELi18ELb0ELi6ELb0ELin1ELb0ELb1ELb1ELb0EE"),
 "prefetch66": re.compile(r"ada_scan32ILi4ELi2ELi18ELb0ELi6ELb0ELin1ELb0ELb1ELb1ELb1EE"),
 "pack64": re.compile(r"xplane64_pack"),
}
def pick(c, tag, needle):
    result = []
    for image in re.split(r"(?m)(?=^Fatbin elf code:)", c):
        if not re.search(r"(?m)^arch = sm_89\s*$", image):
            continue
        headers = list(re.finditer(r"(?m)^\s*Function(?:\s+:\s+(\w+)|\s+(\w+):)[ \t]*$", image))
        for i, h in enumerate(headers):
            symbol = h.group(1) or h.group(2)
            if needle.search(symbol):
                stop = headers[i+1].start() if i+1<len(headers) else len(image)
                result.append((symbol, image[h.end():stop]))
    assert len(result)==1, (tag, [k for k,_ in result])
    return result[0][1]
cta_sync={}; immas={}
for tag, needle in keys.items():
    block = pick(res, tag, needle)
    limits = {k:int(v) for k,v in re.findall(r"\b(REG|STACK|SHARED|LOCAL):(\d+)",block)}
    assert limits.keys() >= {"REG","STACK","SHARED","LOCAL"}, (tag, limits)
    assert limits["STACK"]==limits["LOCAL"]==0 and limits["REG"]<=80 and limits["SHARED"]<=30208,(tag, limits)
    assembly = pick(sass, tag, needle)
    assert not re.search(r"\b[LS]DL\b|\bSTL\b", assembly), (tag,"unexpected local load/store")
    dma=len(re.findall(r"\bLDGSTS\b",assembly))
    rz=len(re.findall(r"\bI2FP[.]F32[.]U32[.]RZ\b",assembly))
    setup_shfl = None
    if tag != "pack64":
        barriers = list(re.finditer(r"\bBAR[.]SYNC", assembly))
        assert len(barriers)>=3, (tag,"missing original CTA barriers")
        cta_sync[tag]=len(barriers)
        immas[tag]=len(re.findall(r"\bIMMA\b",assembly))
        setup_shfl = len(re.findall(r"\bSHFL\b", assembly[barriers[0].end():barriers[1].start()]))
    if tag=="xplane64":
        assert setup_shfl==0 and dma==1 and rz==16 and "LDGDEPBAR" in assembly and re.search(r"\bDEPBAR[.]LE SB0, 0x0", assembly),(tag,dma,rz)
    if tag=="prefetch66":
        assert dma>=3 and rz==16 and "LDGDEPBAR" in assembly and re.search(r"\bDEPBAR[.]LE SB0, 0x0",assembly), (tag,dma,rz)
        assert cta_sync[tag]==cta_sync["xplane64"] and immas[tag]==immas["xplane64"]>0,(tag,cta_sync,immas)
    if tag=="mode18":
        assert setup_shfl>0 and dma==0 and rz==0,(tag,dma,rz)
    print(f"V66_NATIVE {tag} {limits} LDGSTS={dma} I2FP_RZ={rz} stage_SHFL={setup_shfl} PASS")
