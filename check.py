import sys,subprocess
sys.path.insert(0,'local')
from pathlib import Path
import gguf,numpy as np
from tokenizers import Tokenizer
def bf(a):
    u=a.astype('f').view('I')
    return ((u+32767+((u>>16)&1))>>16).astype('<u2')
def fp(a):return (a.astype('I')<<16).view('f')
r=gguf.GGUFReader(Path('local/model.gguf'))
T={t.name:t for t in r.tensors}
t=T['blk.0.shortconv.in_proj.weight']
W=gguf.dequantize(t.data,t.tensor_type)
B=bf(W)
tok=Tokenizer.from_file('local/tokenizer.json')
for word in ['<|startoftext|>','日本','hello']:
    idx=tok.encode(word,add_special_tokens=False).ids[0]
    e=T['token_embd.weight']
    a=gguf.dequantize(e.data[idx:idx+1],e.tensor_type).reshape(-1)
    x=a/np.sqrt(np.mean(a*a)+1e-5)*T['blk.0.attn_norm.weight'].data
    with open('data.bin','wb') as f:
        bf(x).tofile(f)
        B.tofile(f)
    subprocess.run(['./host.exe'],check=True,timeout=25)
    y=np.fromfile('actual.bin','<f4')
    assert y.shape==(6144,) and np.isfinite(y).all()
    for label,z in [('bf16',fp(B)@fp(bf(x))),('fp32',W@x)]:
        rel=np.linalg.norm(y-z)/np.linalg.norm(z)
        print(idx,label,'relative L2',rel,'max abs',abs(y-z).max(),'cos',y@z/(np.linalg.norm(y)*np.linalg.norm(z)),flush=True)
        assert rel < (0.0001 if label=='bf16' else 0.01)
