import json, hashlib, numpy as np
root='/mnt/nvme/corpus/fineweb-edu/tok-mistral32k'
m=json.load(open(f'{root}/manifest.json'))
val=np.fromfile(f'{root}/val.bin',dtype=np.uint16)
ends=np.flatnonzero(val==2); starts=np.r_[0, ends[:-1]+1]
h=lambda d: hashlib.blake2b(d.tobytes(),digest_size=12).digest()
fullk=[h(val[s:e]) for s,e in zip(starts,ends)]
prek=[h(val[s:s+64]) if e-s>=64 else None for s,e in zip(starts,ends)]
F=set(fullk); P=set(k for k in prek if k)
hf=set(); hp=set()
for sh in m['train_shards']:
    a=np.asarray(np.memmap(f"{root}/{sh['file']}",dtype=np.uint16,mode='r'))
    e2=np.flatnonzero(a==2); s2=np.r_[0,e2[:-1]+1]
    for s,e in zip(s2,e2):
        if e-s>=64:
            k=h(a[s:s+64])
            if k in P: hp.add(k)
        k=h(a[s:e])
        if k in F: hf.add(k)
mf=np.zeros(len(val),bool); mp=np.zeros(len(val),bool)
for (s,e),kf,kp in zip(zip(starts,ends),fullk,prek):
    if kf in hf: mf[s:e+1]=True
    if kp in hp: mp[s:e+1]=True
np.save('dup_exact.npy',mf); np.save('dup_prefix.npy',mp)
print(len(starts), mf.mean(), mp.mean(), (mf|mp).mean())
