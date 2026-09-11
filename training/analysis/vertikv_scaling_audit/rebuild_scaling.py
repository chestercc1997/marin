#!/usr/bin/env python3
"""Audit scaling axes and fit matched final losses; never launch training."""

import sys as _path_sys
from pathlib import Path as _RepoPath
from artifact_paths import artifact_id, artifact_path, levanter_source, repo_path, supplementary_path
_path_sys.path.insert(0, str(_RepoPath(__file__).resolve().parents[3]))
from marin_paths import repo_path, checkpoint_path, supplementary_path
import argparse
import csv
import hashlib
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import yaml

ROOT = repo_path()
SUP = supplementary_path()
OUT = Path(__file__).resolve().parent
AN = ROOT / 'training/analysis/downstream_crosscheck'
TARGET = AN / 'vertikv_520m_incremental/figures'
CODE = ROOT / 'code/marin-97cfef3590679c41908f5b9432d853b0228aac8c'
OLMO = SUP / 'experiments/01_lm_quality_scaling'
DEN = 86400 * 1e15
MANIFEST = {}
MARIN_BASELINE = 'reproduction'
FIGURE_STEMS = ('03_loss_scaling_plus_candidate','03_legacy_axis_fitted',
                '05_olmo_paper_scaling_refit','06_marin_olmo_diagnostics',
                '07_sampling_budget_diagnostics','08_baseline_exponent_reference',
                '09_olmo_domain_slope_diagnostics','10_dynamic_conv_fig3_reconstruction',
                '11_olmo_training_trajectory')


def record(path):
    data = path.read_bytes()
    MANIFEST[artifact_id(path)] = hashlib.sha256(data).hexdigest()
    return data


def load(path):
    return json.loads(record(path))


def table(path):
    return list(csv.DictReader(record(path).decode().splitlines()))


def fit(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    assert len(x) >= 2 and np.all(x > 0) and np.all(y > 0)
    slope, intercept = np.polyfit(np.log(x), np.log(y), 1)
    prediction = intercept + slope * np.log(x)
    return {'a': float(np.exp(intercept)), 'alpha': float(-slope), 'n': len(x),
            'log_r2': float(1 - np.sum((np.log(y)-prediction)**2)/np.sum((np.log(y)-np.log(y).mean())**2)),
            'loss_rmse': float(np.sqrt(np.mean((y-np.exp(prediction))**2))),
            'xmin': float(x.min()), 'xmax': float(x.max())}


def crossing(f, loss):
    return float(np.exp((np.log(f['a']) - np.log(loss))/f['alpha']))


def advantage(base, method, loss):
    b, m = crossing(base, loss), crossing(method, loss)
    return {'loss': loss, 'baseline_compute': b, 'vertikv_compute': m,
            'ratio': b/m, 'saved_percent': 100*(1-m/b),
            'both_interpolated': base['xmin'] <= b <= base['xmax'] and method['xmin'] <= m <= method['xmax']}


def full_flops(layers, d, heads, vocab, tokens, extra=0):
    # Same MHA/SwiGLU/full-map formula as pinned Levanter, train=3*forward.
    core = 16 * layers * d*d
    forward = 2*core + layers*(4*4096*d + 3*4096*heads) + 2*d*vocab
    return (3*forward + 6*extra)*tokens/DEN


def downstream_context():
    """Keep protocol-dependent scores separate; never pool cross-suite gains."""
    olmo_rows = table(SUP / 'experiments/02_downstream_evaluation/data/macro_summary.csv')
    transfer = load(SUP / 'experiments/06_marin_transfer/results/report_data.json')
    marin_rows = [{key: row[key] for key in (
        'scale_millions', 'baseline_macro_percent', 'vertikv_macro_percent',
        'macro_delta_baseline_pp')} for row in transfer['scales']]
    paper = {}
    for size, step in ((300, 11520), (520, 10240)):
        path = repo_path('evaluation/results/vertikv_ours/eval_paper') / f'{size}m_step{step}/summary.json'
        result = load(path)
        assert result['state'] == 'COMPLETE' and result['family_count'] == 10
        np.testing.assert_allclose(result['family_macro_accuracy'],
                                   np.mean([row['score'] for row in result['families']]))
        paper[str(size)] = {'path': artifact_id(path), 'checkpoint_step': step,
                           'macro_percent': 100 * result['family_macro_accuracy'],
                           'families': result['families']}
    mechanism_dir = SUP / 'experiments/04_mechanistic_analysis'
    record(mechanism_dir / 'README.md')
    metrics = table(mechanism_dir / 'derived/cross_domain_core_metrics.csv')
    v_read = next(row for row in metrics if row['metric'] == 'v_read_within_sample_token_std_mean')
    shared300 = next(row for row in marin_rows if row['scale_millions'] == 300)
    return {
        'scope': 'Descriptive within-protocol results, not aligned cross-framework evaluation or causal evidence.',
        'olmo_paper_family10': [{
            'size': row['size'], 'macro_percent': 100 * float(row['macro_score']),
            'gain_pp': float(row['delta_vs_baseline_points']),
            'task_count': int(row['task_count'])
        } for row in olmo_rows if row['variant'] == 'gate_f'],
        'marin_shared10': marin_rows,
        'marin_baseline_provenance': transfer['baseline_provenance'],
        'marin_paper_family10': paper,
        'marin_300m_same_checkpoint_suite_gap_pp': shared300['vertikv_macro_percent'] - paper['300']['macro_percent'],
        'mechanistic_context': {
            'scope': 'Archived 150M RWGate, step1750; four domains, eight segments each. Not proven identical to every scaling run; gate variation is not causal contribution.',
            'v_read_within_sample_token_std_mean': float(v_read['cross_domain_mean'])
        }
    }


def pair_plot(series, fits, target, stem, title, xlabel, include_legacy=False,
              olmo=False, *, baseline_key):
    colors = {'official': '#545454', 'reproduction': '#6a54a3', 'vertikv': '#c43952'}
    names = {'official': 'Marin official (reference only)',
             'reproduction': 'Marin baseline (reproduced)', 'vertikv': 'VertiKV'}
    if olmo:
        names['official'] = 'OLMo baseline (archived endpoints)'
    fig, (ax, zoom) = plt.subplots(1, 2, figsize=(13.5, 5.4), gridspec_kw={'width_ratios':[1.6,1]})
    for key, (x, y) in series.items():
        f = fits[key]
        grid = np.geomspace(min(x),max(x),300)
        for a in (ax,zoom):
            a.plot(grid, f['a']*grid**(-f['alpha']), color=colors[key], lw=2.3,
                   ls='--' if key=='official' else '-',
                   label=names[key]+rf": $L={f['a']:.4f}C^{{-{f['alpha']:.5f}}}$")
            a.scatter(x, y, color=colors[key], s=48, marker='D' if key=='vertikv' else 'x', zorder=5)
    scales = (150,300,500,700) if olmo else (130,300,520)
    for i, scale in enumerate(scales):
        x,y=series['vertikv'][0][i],series['vertikv'][1][i]
        ax.annotate(f'{scale}M',(x,y),xytext=((-32,-15) if i==len(scales)-1 else (5,-15)),textcoords='offset points',fontsize=10,color=colors['vertikv'])
    ax.set_ylim(min(series['vertikv'][1])-(.065 if olmo else .045), max(series['official'][1])+.035)
    ratio = advantage(fits[baseline_key],fits['vertikv'],target)
    assert ratio['both_interpolated'], ratio
    xmin,xmax=ratio['vertikv_compute']*.88,ratio['baseline_compute']*1.10
    zoom.set_xlim(xmin,xmax)
    zoom.set_ylim(target-.025,target+.045)
    zoom.axhline(target,color='#888888',lw=1,ls=':')
    for key,x in [(baseline_key,ratio['baseline_compute']),('vertikv',ratio['vertikv_compute'])]:
        zoom.axvline(x,color=colors[key],lw=1,ls=':')
        zoom.scatter([x],[target],color=colors[key],s=55,zorder=6)
    zoom.annotate('',xy=(ratio['baseline_compute'],target),xytext=(ratio['vertikv_compute'],target),
                  arrowprops={'arrowstyle':'<->','color':'#202020','lw':1.7})
    zoom.text((ratio['baseline_compute']+ratio['vertikv_compute'])/2,target+.006,
              f"{ratio['ratio']:.3f}× compute advantage\n{ratio['saved_percent']:.1f}% less compute",ha='center',fontsize=11,
              bbox={'facecolor':'white','edgecolor':'none','alpha':.9,'pad':3})
    ax.set_xscale('log')
    ax.set_title(title,fontsize=13)
    reference_label = 'OLMo baseline' if olmo else 'Reproduced Marin baseline'
    zoom.set_title(f'{reference_label} vs VertiKV at L = {target:.2f}\nZoomed, truncated axes',fontsize=11)
    for a in (ax,zoom):
        a.set_xlabel(xlabel,fontsize=10)
        a.set_ylabel('11-domain validation macro CE' if olmo else 'Paloma C4-en loss (nats/token)')
        a.grid(alpha=.2)
    ax.legend(loc='upper right',frameon=False,fontsize=8.8)
    footer = (f'OLS in log C / log L; {len(scales)} archived scales. Ratio is fitted compute, not runtime speedup.')
    if olmo:
        footer += '\n150/300/500/700M only; missing 200M is not imputed. Paper non-embedding 6ND; different metric/tokenizer from Marin.'
    elif include_legacy:
        footer += '\nHistorical axes retained for compatibility. Arrow uses the reproduced Marin baseline; official curve is reference only.'
    else:
        footer += '\nDense attention + LM head; gate cost uses 6ΔP/token. Arrow uses reproduced-baseline archived values; official curve is reference only.'
    fig.text(.5,.01,footer,ha='center',fontsize=8.3)
    fig.tight_layout(rect=(0,.075,1,1))
    for ext in ('png','pdf'):
        fig.savefig(OUT/f'{stem}.{ext}',dpi=190,bbox_inches='tight')
    plt.close(fig)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--install',action='store_true',help='Back up and replace requested figure only.')
    args=parser.parse_args()
    old=load(AN/'vertikv_300m_incremental/data/baseline_loss_scaling.json')
    evidence_paths = [
        ROOT/'marin_paths.py', OUT/'artifact_paths.py',
        levanter_source('utils/flop_utils.py'),
        levanter_source('main/train_lm.py'),
        levanter_source('models/llama.py'),
        ROOT/'vertikv_marin/model.py', ROOT/'vertikv_marin/optimizer.py',
        ROOT/'data/manifests/OFFICIAL_1P2B_1X_SUBSET.json',
        ROOT/'training/V100_BASELINE_LOSS_DRIFT_DIAGNOSIS_20260825.md',
        SUP/'olmo/train.py', SUP/'olmo/optim.py',
        SUP/'experiments/05_training_throughput/code_snapshots/vertikv/model.py',
        OLMO/'plot_scaling_6nd.py', OLMO/'results/scaling_fits_6nd.csv',
        SUP/'vertikv-overleaf/sections/appendix_a_experimental_configurations.tex',
        SUP/'vertikv-overleaf/sections/appendix_c_training_curve_efficiency.tex',
        OUT/'public_sources/manifest.json',
    ]
    for p in evidence_paths: record(p)
    model=load(ROOT/'training/recipes/VERTIKV_OURS_MARIN_CONTRACT.json')['marin_scales']
    marin=[]
    for i,(size,step,d,h) in enumerate(((130,5120,512,8),(300,11520,768,12),(520,10240,1024,16))):
        contract=load(repo_path(f'training/runs/vertikv_ours/{size}m/RUN_CONTRACT.json'))
        official=load(CODE/f'experiments/optimizer_sweep/Analysis/Results/adamw/{size}m/1/result.json')
        recipe=load(ROOT/f'training/recipes/official_1x_gpu4/{size}m_gpu4.json')
        paloma=load(AN/f'vertikv_{size}m_incremental/results/vertikv_{size}m_paloma_c4_en.json')
        tokens=step*contract['global_batch_sequences']*4096
        n=16*32*d*d; extra=model[f'{size}m']['added_parameters']
        assert paloma['state']=='COMPLETE' and paloma['checkpoint_step']==step
        assert contract['execution_steps']==step and contract['optimizer_schedule_train_steps']==step
        assert recipe['model']['core_parameters']==n and recipe['budget']['target_tokens']==tokens
        marin.append({'size':size,'width':d,'layers':32,'heads':h,'core_params':n,
            'total_params':n+65*d+2*d*128256,'extra_params':extra,'tokens':tokens,
            'official_loss':official['result']['Baseline'],'official_best_loss':official['min_loss'],
            'official_config':official['best_config'],
            'recipe_optimizer':recipe['optimizer'],
            'reproduction_loss':old['reconstruction_points'][i]['paloma_c4_en_loss'],
            'vertikv_loss':paloma['paloma_c4_en_loss'],
            'legacy_C':old['reconstruction_points'][i]['compute_pflop_days'],
            'legacy_V_C':old['reconstruction_points'][i]['compute_pflop_days']*(n+extra)/n,
            'core_C':6*n*tokens/DEN,'core_V_C':6*(n+extra)*tokens/DEN,
            'full_C':full_flops(32,d,h,128256,tokens),
            'full_V_C':full_flops(32,d,h,128256,tokens,extra),
            'contract':contract})
    modes={}
    for mode in ('legacy','core','full'):
        series={key:([r[f'{mode}_V_C' if key=='vertikv' else f'{mode}_C'] for r in marin],
                      [r[f'{key}_loss'] for r in marin]) for key in ('official','reproduction','vertikv')}
        fs={key:fit(*v) for key,v in series.items()}
        sens=[advantage(fs[MARIN_BASELINE],fs['vertikv'],t) for t in (3.12,3.15,3.2,3.3,3.4)]
        loo={key:[fit(np.delete(x,i),np.delete(y,i))['alpha'] for i in range(3)] for key,(x,y) in series.items()}
        modes[mode]={'fits':fs,'comparison_baseline':MARIN_BASELINE,
                     'target_315':advantage(fs[MARIN_BASELINE],fs['vertikv'],3.15),
                     'vs_reproduction_315':advantage(fs['reproduction'],fs['vertikv'],3.15),
                     'vs_official_315':advantage(fs['official'],fs['vertikv'],3.15),
                     'official_target_sensitivity':[advantage(fs['official'],fs['vertikv'],t) for t in (3.12,3.15,3.2,3.3,3.4)],
                     'target_sensitivity':sens,'leave_one_out_alpha':loo}
        if mode in ('legacy','full'):
            pair_plot(series,fs,3.15,'03_loss_scaling_plus_candidate' if mode=='full' else '03_legacy_axis_fitted',
                      'Marin: calibrated analytical compute' if mode=='full' else 'Marin: historical-coordinate sensitivity',
                      r'Training compute $C$ (PFLOP-days)' if mode=='full' else 'Historical compute proxy (PFLOP-days)',mode=='legacy',
                      baseline_key=MARIN_BASELINE)
    olmo=[]
    rows=table(OLMO/'results/scaling_points_6nd.csv')
    for size in ('150M','300M','500M','700M'):
        cfgpaths=sorted((OLMO/f'runs/{size}/configs').rglob('*baseline*.yaml'))
        cfgpath=next(p for p in cfgpaths if p.name.startswith('dolma17-'))
        cfg=yaml.safe_load(record(cfgpath));d=cfg['model']['d_model'];layers=cfg['model']['n_layers'];h=cfg['model']['n_heads']
        b=next(r for r in rows if r['size']==size and r['variant']=='baseline')
        v=next(r for r in rows if r['size']==size and r['variant']=='gate_f')
        hist=table(OLMO/f'runs/{size}/derived/{size.lower()}_baseline_history.csv')
        last=next(r for r in reversed(hist) if r.get('eval/validation_macro_ce'))
        core=16*layers*d*d
        entry={'size':size,'baseline':b,'vertikv':v,'config':cfg,'config_path':artifact_id(cfgpath),
            'last_eval':last,'core_params':core,'full_C':full_flops(layers,d,h,50304,float(b['training_tokens'])),
            'full_V_C':full_flops(layers,d,h,50304,float(v['training_tokens']),int(v['gate_extra_parameters'])),
            'uniform_core_C':6*core*float(b['training_tokens'])/DEN,
            'uniform_core_V_C':6*(core+int(v['gate_extra_parameters']))*float(v['training_tokens'])/DEN,
            'gain_ce':float(b['final_validation_macro_ce'])-float(v['final_validation_macro_ce'])}
        vhist=OLMO/f'runs/{size}/derived/{size.lower()}_gate_f_history.csv'
        if vhist.exists():
            entry['vertikv_last_eval']=next(r for r in reversed(table(vhist)) if r.get('eval/validation_macro_ce'))
        olmo.append(entry)
    ofs={}
    for mode in ('paper','uniform_core','full'):
        for variant,key in [('baseline','C'),('vertikv','V_C')]:
            x=[float(r[variant]['compute_6nd_pflop_days']) if mode=='paper' else r[f'{mode}_{key}'] for r in olmo]
            y=[float(r[variant]['final_validation_macro_ce']) for r in olmo]
            ofs[f'{mode}_{variant}']=fit(x,y)
    oa=advantage(ofs['paper_baseline'],ofs['paper_vertikv'],2.92)
    oseries={key:([float(r[variant]['compute_6nd_pflop_days']) for r in olmo],
                  [float(r[variant]['final_validation_macro_ce']) for r in olmo])
             for key,variant in [('official','baseline'),('vertikv','vertikv')]}
    pair_plot(oseries, {'official':ofs['paper_baseline'],'vertikv':ofs['paper_vertikv']},
              2.92,'05_olmo_paper_scaling_refit','OLMo paper: four-point refit',
              'Paper non-embedding 6ND (PFLOP-days)',olmo=True,baseline_key='official')
    fig,(gainax,expax)=plt.subplots(1,2,figsize=(12,4.7))
    for label,sizes,gains in [
        ('OLMo: 11-domain macro CE',[int(r['size'][:-1]) for r in olmo],
         [100*r['gain_ce']/float(r['baseline']['final_validation_macro_ce']) for r in olmo]),
        ('Marin: reproduced baseline, C4-en',[r['size'] for r in marin],
         [100*(r['reproduction_loss']-r['vertikv_loss'])/r['reproduction_loss'] for r in marin])]:
        gainax.plot(sizes,gains,marker='o',lw=2,label=label)
    gainax.set(xlabel='Model scale label (M; not matched total parameters)',ylabel='Within-setting relative CE reduction (%)',title='Marin gains are non-monotonic across scales')
    gainax.legend(fontsize=9);gainax.grid(alpha=.2)
    names=['Marin historical','Marin core 6ND','Marin full','OLMo paper 6ND','OLMo full']
    bx=[modes[k]['fits'][MARIN_BASELINE]['alpha'] for k in ('legacy','core','full')]+[ofs[k+'_baseline']['alpha'] for k in ('paper','full')]
    vx=[modes[k]['fits']['vertikv']['alpha'] for k in ('legacy','core','full')]+[ofs[k+'_vertikv']['alpha'] for k in ('paper','full')]
    xx=np.arange(len(names));expax.bar(xx-.17,bx,.34,label='Baseline');expax.bar(xx+.17,vx,.34,label='VertiKV')
    expax.set_xticks(xx,names,rotation=18,ha='right',fontsize=8)
    expax.set(ylabel=r'Fitted exponent $\alpha$ in $L=aC^{-\alpha}$',title='Exponent changes with compute definition')
    expax.legend();expax.grid(axis='y',alpha=.2)
    fig.tight_layout()
    for ext in ('png','pdf'):fig.savefig(OUT/f'06_marin_olmo_diagnostics.{ext}',dpi=180,bbox_inches='tight')
    plt.close(fig)
    # Current figure's 1.2B point remains a holdout; disclose predictive error.
    hold=load(CODE/'experiments/optimizer_sweep/Analysis/Results/adamw/1.2b/1/result.json')['result']['Baseline']
    hc=full_flops(32,1536,24,128256,20*16*32*1536**2)
    hf=modes['full']['fits']['official'];pred=hf['a']*hc**(-hf['alpha'])
    report={'formula':'C_full = [3*(2*Ncore + L*(4*S*d+3*S*H) + 2*d*V) + 6*extra] * tokens / (86400*1e15)',
            'comparison_baseline':MARIN_BASELINE,
            'comparison_note':'Marin equal-loss arrows and main diagnostics use the reproduced baseline; official fits are reference only.',
            'scope':'Dense full-map analytical FLOPs; excludes rematerialization and gate elementwise work; no hardware timing claims.',
            'marin':marin,'marin_fits':modes,'olmo':olmo,'olmo_fits':ofs,'olmo_advantage_292':oa,
            'downstream_context':downstream_context(),
            'holdout':{'size':'1.2B','loss':hold,'compute':hc,'predicted_loss':pred,'prediction_error':pred-hold},
            'historic_fit':old['official_fit']}
    (OUT/'audit.json').write_text(json.dumps(report,indent=2)+'\n')
    with (OUT/'calibrated_points.csv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=[k for k in marin[0] if k not in ('contract','official_config','recipe_optimizer')]);writer.writeheader()
        writer.writerows({k:v for k,v in r.items() if k in writer.fieldnames} for r in marin)
    import audit_sampling
    audit_sampling.main()
    sampling=load(OUT/'sampling_audit.json')
    record(OUT/'sampling_source_manifest.json')
    record(OUT/'audit_sampling.py')
    fig,(tax,pax)=plt.subplots(1,2,figsize=(12,4.8))
    for framework,color in [('Marin','#c43952'),('OLMo','#2566a1')]:
        points=[p for p in sampling['token_budgets'] if p['framework']==framework and p['variant']=='baseline']
        for field,style,label in [('tokens_per_core_parameter','-','core'),('tokens_per_total_parameter','--','total')]:
            tax.plot([int(p['size'][:-1]) for p in points],[p[field] for p in points],
                     marker='o',ls=style,color=color,label=f'{framework}: D / N_{label}')
    tax.set(xlabel='Model scale label (M)',ylabel='Processed training tokens / parameter',title='"20 tokens / parameter" uses different N')
    tax.legend(fontsize=9);tax.grid(alpha=.2)
    prefixes=sampling['olmo_reconstructed_prefixes']
    pax.bar([p['size'] for p in prefixes],[p['max_domain_difference_pp'] for p in prefixes],color='#2566a1')
    pax.set(ylabel='Max. absolute domain-share deviation (pp)',xlabel='OLMo baseline scale',title='Reconstructed prefix vs frozen pool mix')
    pax.grid(axis='y',alpha=.2)
    fig.text(.5,.015,'Index reconstruction from seed 6198 and the 242-file manifest, not archived actual-batch fingerprints. Tokens are processed, not effective unmasked targets.',ha='center',fontsize=8)
    fig.tight_layout(rect=(0,.055,1,1))
    for ext in ('png','pdf'):fig.savefig(OUT/f'07_sampling_budget_diagnostics.{ext}',dpi=180,bbox_inches='tight')
    plt.close(fig)
    import audit_exponent_reference
    audit_exponent_reference.main()
    for name in ('audit_exponent_reference.py','exponent_reference_audit.json','exponent_reference_sources.json'):
        record(OUT/name)
    import audit_training_trajectory
    audit_training_trajectory.main()
    for name in ('audit_training_trajectory.py','training_trajectory_audit.json',
                 'training_trajectory_sources.json','olmo_fraction_aligned_validation.csv'):
        record(OUT/name)
    (OUT/'source_manifest.json').write_text(json.dumps(MANIFEST,indent=2)+'\n')
    artifacts={}
    for stem in FIGURE_STEMS:
        for ext in ('png','pdf'):
            p=OUT/f'{stem}.{ext}'
            artifacts[p.name]={'sha256':hashlib.sha256(p.read_bytes()).hexdigest(),'bytes':p.stat().st_size}
    artifact_manifest={'generated_at_utc':datetime.now(timezone.utc).isoformat(),
        'comparison_baseline':MARIN_BASELINE,
        'script':artifact_id(Path(__file__).resolve()),'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'input_manifest_sha256':hashlib.sha256((OUT/'source_manifest.json').read_bytes()).hexdigest(),
        'audit_sha256':hashlib.sha256((OUT/'audit.json').read_bytes()).hexdigest(),
        'files':artifacts}
    (OUT/'figure_artifact_manifest.json').write_text(json.dumps(artifact_manifest,indent=2)+'\n')
    print(json.dumps({'marin_full':modes['full'],'marin_legacy':modes['legacy']['fits'],
                      'marin_core':modes['core']['fits'],'olmo_fits':ofs,'olmo_ratio':oa,'holdout':report['holdout']},indent=2))
    if args.install:
        previous_audit=TARGET/'scaling_calibration_audit.json'
        if previous_audit.exists() and json.loads(previous_audit.read_text()).get('comparison_baseline') != MARIN_BASELINE:
            reference_backup=TARGET/'before_reproduced_baseline_reference_20260911'
            reference_backup.mkdir(exist_ok=True)
            for name in [*artifacts,'scaling_calibration_audit.json','scaling_figure_artifact_manifest.json']:
                if (TARGET/name).exists() and not (reference_backup/name).exists():
                    shutil.copy2(TARGET/name,reference_backup/name)
        backup=TARGET/'before_scaling_calibration_20260911';backup.mkdir(exist_ok=True)
        for name in artifacts:
            if (TARGET/name).exists() and not (backup/name).exists():shutil.copy2(TARGET/name,backup/name)
            shutil.copy2(OUT/name,TARGET/name)
        shutil.copy2(OUT/'audit.json',TARGET/'scaling_calibration_audit.json')
        shutil.copy2(OUT/'figure_artifact_manifest.json',TARGET/'scaling_figure_artifact_manifest.json')
        print('Installed calibrated figure; previous PNG/PDF preserved in',backup)
    import render_report
    render_report.main()


if __name__=='__main__':main()
