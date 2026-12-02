# V53 constrained codebook search; no GPU assumptions in algebraic gate.
from itertools import combinations
from pathlib import Path
from functools import lru_cache
def fixed(x):
    e=(x>>3)&15
    v=((x&7)+(8 if e else 0)) << max(e-1,0)
    return -v if x&128 else v
codes=[x for x in range(256) if (x&127)!=127]
vals=sorted({abs(fixed(x)) for x in codes})
digit_codes={fixed(x)//512:x for x in codes if fixed(x)%512==0 and -15<=fixed(x)//512<=15}
digit_codes[0]=0
assert set(digit_codes)==set(range(-15,16))
def solver(shifts):
    w=[1<<s for s in shifts]
    @lru_cache(None)
    def solve(x,i):
        if i==len(w)-1:
            return (x//w[i],) if x%w[i]==0 and abs(x//w[i])<=15 else None
        if abs(x)>15*sum(w[i:]): return None
        for d in sorted(range(-15,16),key=lambda d:(abs(d),d)):
            z=x-d*w[i]
            if z%w[i+1]: continue
            t=solve(z,i+1)
            if t is not None:return (d,)+t
        return None
    return solve
chosen=None
counts=[]
for p in range(2,6):
    tried=feasible=0
    for tail in combinations(range(1,18),p-1):
        shifts=(0,)+tail
        tried+=1
        if 15*sum(1<<s for s in shifts)<max(vals):continue
        s=solver(shifts)
        if all(s(v,0) is not None for v in vals):
            feasible+=1
            if chosen is None:chosen=shifts
            # For first feasible limb count, stop after first witness.
            break
    counts.append((p,tried,feasible))
    print("[V53_SEARCH] limbs=%d searched=%d witness=%d"%(p,tried,feasible))
    if chosen is not None:break
assert chosen is not None and len(chosen)<=5
s=solver(chosen)
rep={}
for x in codes:
    d=s(abs(fixed(x)),0)
    if fixed(x)<0:d=tuple(-y for y in d)
    assert sum(y*(1<<i) for y,i in zip(d,chosen))==fixed(x)
    rep[x]=d
for x in codes:
    for y in codes:
        z=sum(a*b*(1<<(i+j)) for a,i in zip(rep[x],chosen) for b,j in zip(rep[y],chosen))
        assert z==fixed(x)*fixed(y)
# Store device FP8 integer digit encodings. Pad unused planes if search changes.
out=Path("build/generated/v53_encoding.cuh")
out.parent.mkdir(parents=True,exist_ok=True)
rows=[]
for x in range(256):
    d=rep.get(x,(0,)*len(chosen))
    rows.append("{"+",".join(str(digit_codes[i]) for i in d)+"}")
out.write_text("#pragma once\nconstexpr int V53_LIMBS="+str(len(chosen))+";\n__device__ __constant__ int v53_shifts[V53_LIMBS]={"+",".join(map(str,chosen))+"};\n__device__ __constant__ uint8_t v53_digits[256][V53_LIMBS]={\n"+",\n".join(rows)+"\n};\n",encoding="utf-8")
print("[V53_SEARCH_GATE] finite_pairs=64516 shifts="+str(chosen)+" dense_cross_mmas="+str(len(chosen)**2)+" PASS; bounded family only")
