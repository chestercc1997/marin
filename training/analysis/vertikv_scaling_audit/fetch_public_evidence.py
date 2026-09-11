#!/usr/bin/env python3
"""Download small official configs and an evaluation preview, never weights."""
import datetime
import hashlib
import json
import urllib.request
from pathlib import Path

OUT=Path(__file__).resolve().parent/'public_sources'
URLS={
 'lm_engine_model_wrapper_a5c65ed.py':'https://raw.githubusercontent.com/open-lm-engine/lm-engine/a5c65ed15e67f6ab5471744d16ccc97e2d481acf/lm_engine/training/model_wrapper/base.py',
 'olmo_ladder_current.py':'https://raw.githubusercontent.com/allenai/OLMo-ladder/main/src/ladder/ladder.py',
 'olmo_ladder_original.py':'https://raw.githubusercontent.com/allenai/OLMo/main/scripts/ladder.py',
 'datadecide_150m_config.json':'https://huggingface.co/allenai/DataDecide-dolma1_7-150M/resolve/main/config.json',
 'datadecide_readme.md':'https://huggingface.co/allenai/DataDecide-dolma1_7-150M/raw/main/README.md',
 'datadecide_eval_preview.json':'https://datasets-server.huggingface.co/first-rows?dataset=allenai%2FDataDecide-eval-results&config=default&split=train',
 'olmo_official_readme.md':'https://raw.githubusercontent.com/allenai/OLMo/main/README.md',
 'levanter_data_loader_design.html':'https://levanter.readthedocs.io/en/latest/design/Data-Loader-Design/',
 'marin_source_pool_reproduction.html':'https://marin.readthedocs.io/en/latest/reproducibility/pretraining-source-pool/',
}
OUT.mkdir(exist_ok=True)
manifest=json.loads((OUT/'manifest.json').read_text()) if (OUT/'manifest.json').exists() else {}
for name,url in URLS.items():
    if (OUT/name).exists():
        data=(OUT/name).read_bytes()
        retrieved=manifest.get(name,{}).get('retrieved_at_utc','unknown: cached before timestamp tracking')
    else:
        request=urllib.request.Request(url,headers={'User-Agent':'VertiKV-research-audit/1.0'})
        try:
            with urllib.request.urlopen(request,timeout=40) as response:
                data=response.read(2_000_001)
            retrieved=datetime.datetime.now(datetime.timezone.utc).isoformat()
        except Exception as exc:
            manifest[name]={'url':url,'error':str(exc)}
            print(name,str(exc))
            continue
    assert len(data)<=2_000_000
    (OUT/name).write_bytes(data)
    manifest[name]={'url':url,'retrieved_at_utc':retrieved,
                    'sha256':hashlib.sha256(data).hexdigest(),'bytes':len(data)}
    print(name,len(data))
(OUT/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
