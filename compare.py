from pathlib import Path
import statistics, subprocess, json
results={'one':[],'eight':[]}
ref=Path('actual.bin').read_bytes()
assert len(ref)==6144*4
for key in ['one','eight','eight','one']:
    raw=subprocess.check_output(['./host.exe']+(['single/'] if key=='one' else []),timeout=30)
    values=list(map(float,raw.splitlines()))
    assert len(values)==30 and Path('actual.bin').read_bytes()==ref
    results[key]+=values
    print(key,statistics.median(values))
for k,v in results.items():print(k,statistics.median(v),len(v))
Path('times.json').write_text(json.dumps(results))
