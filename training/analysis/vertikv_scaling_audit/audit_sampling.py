#!/usr/bin/env python3
"""Reconstruct sampler indices from archived settings, without reading training tokens."""

import sys as _path_sys
from pathlib import Path as _RepoPath
from artifact_paths import artifact_id, artifact_path, levanter_source, repo_path, supplementary_path
_path_sys.path.insert(0, str(_RepoPath(__file__).resolve().parents[3]))
from marin_paths import repo_path, checkpoint_path, supplementary_path
import ast
import csv
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import yaml

OUT=Path(__file__).resolve().parent
SUP=supplementary_path()
MARIN=repo_path()
CODE=MARIN/'code/marin-97cfef3590679c41908f5b9432d853b0228aac8c'
LEV=levanter_source()
MANIFEST={}


def read(p):
    data=p.read_bytes();MANIFEST[artifact_id(p)]=hashlib.sha256(data).hexdigest();return data.decode()


def main():
    results=json.loads(read(OUT/'audit.json'))
    pool=SUP/'data/dolma17/manifests/train'
    meta=json.loads(read(pool/'metadata.json'))
    ranges=list(csv.DictReader(read(pool/'ranges.csv').splitlines()))
    summary=list(csv.DictReader(read(pool/'source_summary.csv').splitlines()))
    logical=read(pool/'logical_paths.txt').splitlines()
    assert logical==[row['sample_relative_path'] for row in ranges]
    configs=[]
    for p in sorted((SUP/'experiments/01_lm_quality_scaling/runs').glob('*/configs/h800_*/*.yaml')):
        cfg=yaml.safe_load(read(p))
        paths=cfg.get('data',{}).get('paths') or []
        if not paths:continue
        rel=['/'.join(Path(x).parts[-2:]) for x in paths]
        configs.append({'path':artifact_id(p),'seed':cfg.get('seed'),
            'data_seed':cfg['data'].get('seed',cfg.get('seed')),
            'ordered_paths_match_manifest':rel==logical,'files':len(paths),
            'paths_sha256':hashlib.sha256(json.dumps(paths).encode()).hexdigest(),
            'global_batch':cfg.get('global_train_batch_size'),'epoch':cfg.get('epoch') or 0,
            'restore_dataloader':cfg.get('restore_dataloader',True),
            'load_path':cfg.get('load_path'),'fast_forward_batches':cfg.get('fast_forward_batches'),
            'instance_filter':cfg['data'].get('instance_filter'),
            'generate_doc_lengths':cfg['data'].get('generate_doc_lengths',False),
            'raw_files_present':sum(Path(x).is_file() for x in paths)})
    # Execute the exact archived index builder, detached from torch/distributed I/O.
    sampler_path=SUP/'olmo/data/iterable_dataset.py'
    tree=ast.parse(read(sampler_path));cls=next(n for n in tree.body if isinstance(n,ast.ClassDef))
    fn=next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=='_build_global_indices')
    ns={'np':np};exec(compile(ast.Module(body=[fn],type_ignores=[]),str(sampler_path),'exec'),ns)
    obj=SimpleNamespace(dataset=range(meta['actual_chunks']),shuffle=True,seed=6198,epoch=0,
                        drop_last=True,total_size=meta['actual_chunks'])
    indices=ns[fn.name](obj)
    assert len(np.unique(indices))==len(indices)
    np.testing.assert_array_equal(indices,ns[fn.name](obj))
    edges=np.cumsum([int(row['chunks']) for row in ranges])
    sources=list(dict.fromkeys(row['source'] for row in ranges))
    file_sources=np.asarray([sources.index(row['source']) for row in ranges])
    domain_ids=file_sources[np.searchsorted(edges,indices,side='right')]
    full_counts=np.bincount(domain_ids,minlength=len(sources))
    budgets=[];prefixes=[];domain_rows=[]
    for row in results['olmo']:
        b=row['baseline'];tokens=int(float(b['training_tokens']));n=tokens//4096
        counts=np.bincount(domain_ids[:n],minlength=len(sources))
        for i,source in enumerate(sources):
            domain_rows.append({'size':row['size'],'source':source,'sequences':int(counts[i]),
                'prefix_fraction':float(counts[i]/n),'pool_fraction':float(full_counts[i]/len(indices)),
                'difference_pp':float(100*(counts[i]/n-full_counts[i]/len(indices)))})
        prefixes.append({'size':row['size'],'consumed_fraction':n/len(indices),
            'reconstructed_prefix_sha256':hashlib.sha256(indices[:n].tobytes()).hexdigest(),
            'max_domain_difference_pp':float(max(abs(counts/n-full_counts/len(indices)))*100)})
        for variant in ('baseline','vertikv'):
            item=row[variant];d=int(float(item['training_tokens']))
            total=int(item['total_parameters']);ne=int(item['non_embedding_parameters'])
            core=row['core_params']+(int(item['gate_extra_parameters']) if variant=='vertikv' else 0)
            budgets.append({'framework':'OLMo','size':row['size'],'variant':variant,
                'tokens':d,'total_parameters':total,'non_embedding_parameters':ne,'core_parameters':core,
                'tokens_per_total_parameter':d/total,'tokens_per_non_embedding_parameter':d/ne,
                'tokens_per_core_parameter':d/core,'pool_consumed_fraction':d/meta['actual_tokens']})
    for row in results['marin']:
        for variant in ('baseline','vertikv'):
            extra=row['extra_params'] if variant=='vertikv' else 0
            total=row['total_params']+extra;core=row['core_params']+extra
            ne=total-row['width']*128256
            budgets.append({'framework':'Marin','size':str(row['size'])+'M','variant':variant,
                'tokens':row['tokens'],'total_parameters':total,'non_embedding_parameters':ne,'core_parameters':core,
                'tokens_per_total_parameter':row['tokens']/total,'tokens_per_non_embedding_parameter':row['tokens']/ne,
                'tokens_per_core_parameter':row['tokens']/core,'pool_consumed_fraction':None})
    weights={'dclm_baseline':3.8,'starcoderdata':.25,'proofpile_2':.055}
    counts={k:int(v/sum(weights.values())*2048) for k,v in weights.items()}
    counts['dclm_baseline']+=2048-sum(counts.values())
    msubset=json.loads(read(MARIN/'data/manifests/OFFICIAL_1P2B_1X_SUBSET.json'))
    mcomponents={k:{q:c.get(q) for q in ('selection_seed','selection_domain','selected_file_count','resolved_commit')}
                 for k,c in msubset['components'].items()}
    native=json.loads(read(MARIN/'provenance/NATIVE_TOKENIZATION_VERIFICATION.json'))
    for name,c in mcomponents.items():
        nc=native['components'][name]
        c['available_token_count']=nc['input_ids_data_size']
        c['allow_test_in_train']=nc['allow_test_in_train']
        for size in (130,300,520):
            row=next(r for r in results['marin'] if r['size']==size)
            c[f'fraction_consumed_{size}m']=row['tokens']*(counts[name]/2048)/nc['input_ids_data_size']
    log=MARIN/'training/logs/v100_vertikv/520m/all-32gpu/full/rank-24/vertikv-ours-520m-v100-all-32gpu-full.log.log'
    read(log)
    # Source evidence for code-derived Marin defaults and resume semantics.
    for p in [LEV/'data/text.py',LEV/'data/mixture.py',LEV/'main/train_lm.py',LEV/'trainer.py',
        CODE/'experiments/simple_train_config.py',CODE/'experiments/defaults.py',
        MARIN/'training/tools/plan_official_1p2b_subset.py',
        MARIN/'training/tools/run_official_1x_v100_ray32.py',MARIN/'training/tools/run_vertikv_ours_v100_ray32.py',
        SUP/'olmo/config.py',SUP/'olmo/train.py',SUP/'olmo/data/__init__.py',SUP/'olmo/data/memmap_dataset.py',
        SUP/'data/dolma17/prepare_sample_manifest.py']:
        read(p)
    result={'scope':'Config/index reconstruction, not an audit of actual token batches consumed by historic runs.',
        'olmo_pool':meta,'olmo_configs':configs,'olmo_all_paths_match':all(c['ordered_paths_match_manifest'] for c in configs),
        'olmo_data_seeds':sorted(set(c['data_seed'] for c in configs)),
        'olmo_reconstructed_prefixes':prefixes,'olmo_first_32_indices':indices[:32].tolist(),
        'olmo_pool_max_source_allocation_error_ppm':max(abs(float(s['difference_ppm'])) for s in summary),
        'marin':{'trainer_seed_from_code':0,'data_seed_override_from_code':None,'shuffle':True,
            'permutation_type_from_code_and_520m_log':'linear','mixture_block_size':2048,
            'counts_per_block':counts,'weights':weights,'components':mcomponents,
            'official_actual_stream_identity':'NOT_VERIFIED: full-pool vs local subset',
            'local_baseline_vs_vertikv':'Same data builder settings; equality requires same cache bytes/order and runtime defaults.'},
        'token_budgets':budgets}
    (OUT/'sampling_audit.json').write_text(json.dumps(result,indent=2)+'\n')
    for name,rows in [('token_parameter_budgets.csv',budgets),('olmo_reconstructed_domain_prefixes.csv',domain_rows)]:
        with (OUT/name).open('w') as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    (OUT/'sampling_source_manifest.json').write_text(json.dumps(MANIFEST,indent=2)+'\n')
    print(json.dumps({'configs_checked':len(configs),'all_paths_match':result['olmo_all_paths_match'],
        'seeds':result['olmo_data_seeds'],'prefixes':prefixes,'marin_counts':counts,
        'budgets':[r for r in budgets if r['variant']=='baseline']},indent=2))


if __name__=='__main__':main()
