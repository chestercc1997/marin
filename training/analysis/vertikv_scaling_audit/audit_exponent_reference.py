#!/usr/bin/env python3
"""Read-only slope diagnostics and vector extraction from Dynamic Conv Fig.3."""
import csv
import hashlib
import json
import re
import xml.etree.ElementTree as ET
from pathlib import Path
from artifact_paths import artifact_id, artifact_path, levanter_source, repo_path, supplementary_path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import curve_fit

import rebuild_scaling as base

OUT = Path(__file__).resolve().parent
SOURCES = OUT / 'public_sources'
NUMBER = r'[-+]?(?:\d*\.\d+|\d+)(?:[eE][-+]?\d+)?'
REF_ALPHA = .054


def numbers(value):
    return np.asarray([float(v) for v in re.findall(NUMBER, value)])


def extract_figure(path):
    root = ET.parse(path).getroot()
    height = float(root.attrib['viewBox'].split()[3])
    paths = list(root.iter('{http://www.w3.org/2000/svg}path'))
    grids = [p.attrib['d'] for p in paths if p.get('stroke') == '#b0b0b0']
    xticks = sorted(numbers(d)[0] for d in grids if 'V' in d)
    yticks = sorted(numbers(d)[1] for d in grids if 'H' in d)
    assert len(xticks) == 3 and len(yticks) == 5
    # Tick labels visually checked against the PDF: C=.1,1,10; L=2.4,...,3.2.
    xmap = np.polyfit(xticks, [-1, 0, 1], 1)
    ymap = np.polyfit(yticks, [2.4, 2.6, 2.8, 3, 3.2], 1)
    np.testing.assert_allclose(np.polyval(xmap, xticks), [-1, 0, 1], atol=2e-7)
    np.testing.assert_allclose(np.polyval(ymap, yticks), [2.4, 2.6, 2.8, 3, 3.2], atol=2e-7)
    groups = {}
    for color, name in [('#ccc5b9', 'baseline'), ('#eb5e28', 'method'), ('#f4a261', 'method')]:
        markers = [p for p in paths if p.get('stroke') == color and p.get('stroke-width') == '2'
                   and p.get('d', '').startswith('M-4.472136')]
        if not markers:
            continue
        xy = sorted((numbers(p.attrib['transform'])[-2:] for p in markers), key=lambda a: a[0])
        assert len(xy) == 5, (path, color, len(xy))
        x = 10 ** np.polyval(xmap, [p[0] for p in xy])
        y = np.polyval(ymap, [height - p[1] for p in xy])
        lines = [p for p in paths if p.get('stroke') == color and p.get('stroke-width') == '3.5'
                 and len(numbers(p.attrib['d'])) > 10]
        assert len(lines) == 1
        line = numbers(lines[0].attrib['d']).reshape(-1, 2)
        cx, cy = 10 ** np.polyval(xmap, line[:, 0]), np.polyval(ymap, line[:, 1])
        cf = base.fit(cx, cy)
        nls, _ = curve_fit(lambda c, a, alpha: a*c**(-alpha), x, y, p0=[2.8, .054])
        groups[name] = {'compute': x.tolist(), 'loss': y.tolist(), 'point_log_ols': base.fit(x, y),
                        'point_loss_nls': {'a': float(nls[0]), 'alpha': float(nls[1])},
                        'drawn_curve_fit': cf,
                        'drawn_curve_max_loss_residual': float(np.max(np.abs(cf['a']*cx**(-cf['alpha'])-cy)))}
    assert set(groups) == {'baseline', 'method'}, groups.keys()
    ticks = [numbers(p.attrib['d']) for p in paths if p.get('stroke') == '#000000'
             and p.get('stroke-width') == '1.4' and 'V' in p.attrib['d']]
    assert len(ticks) == 2
    loss = float(np.polyval(ymap, (ticks[0][1]+ticks[0][2])/2))
    ends = sorted(float(10**np.polyval(xmap, t[0])) for t in ticks)
    return {'source': artifact_id(path), 'scope': 'Coordinates extracted from published SVG, not original run logs. Tick calibration checked against PDF.',
            'series': groups, 'arrow': {'loss': loss, 'method_compute': ends[0],
                                      'baseline_compute': ends[1], 'ratio': ends[1]/ends[0]},
            'coordinate_calibration': {'x_ticks': xticks, 'y_ticks': yticks}}


def diagnose(x, y):
    x, y = np.asarray(x), np.asarray(y)
    f = base.fit(x, y)
    adjacent = -np.diff(np.log(y))/np.diff(np.log(x))
    intercept = np.mean(np.log(y) + REF_ALPHA*np.log(x))
    reference = np.exp(intercept) * x**(-REF_ALPHA)
    # Anchoring at the largest observed point isolates the slope, not height.
    anchored = y[-1] * (x/x[-1])**(-REF_ALPHA)
    return {'fit': f, 'adjacent_alpha': adjacent.tolist(),
            'leave_one_out_alpha': [base.fit(np.delete(x,i), np.delete(y,i))['alpha'] for i in range(len(x))],
            'fixed_054_best_intercept': float(np.exp(intercept)),
            'fixed_054_loss_rmse': float(np.sqrt(np.mean((reference-y)**2))),
            'fixed_054_residual_loss': (y-reference).tolist(),
            'anchored_054_losses': anchored.tolist(),
            'smallest_loss_excess_vs_anchored_054': float(y[0]-anchored[0])}


def main():
    audit = json.loads((OUT/'audit.json').read_text())
    dyn = {name: extract_figure(SOURCES/f'dynamic_conv_fig3_{name}.svg') for name in ('qkv','all_linear')}
    marin, olmo = audit['marin'], audit['olmo']
    omacro = [float(p['baseline']['final_validation_macro_ce']) for p in olmo]
    oc4 = [float(p['last_eval']['eval/c4_en-validation/CrossEntropyLoss']) for p in olmo]
    my = [p['reproduction_loss'] for p in marin]
    axes = {
        'olmo': {'paper': [float(p['baseline']['compute_6nd_pflop_days']) for p in olmo],
                 'core': [p['uniform_core_C'] for p in olmo],
                 'full': [p['full_C'] for p in olmo],
                 'core_attention': [(6*p['core_params']+12*p['config']['model']['n_layers']*p['config']['model']['d_model']*4096)*float(p['baseline']['training_tokens'])/base.DEN for p in olmo],
                 'ne_attention': [float(p['baseline']['compute_6nd_pflop_days'])+12*p['config']['model']['n_layers']*p['config']['model']['d_model']*4096*float(p['baseline']['training_tokens'])/base.DEN for p in olmo]},
        'marin': {'legacy': [p['legacy_C'] for p in marin], 'core': [p['core_C'] for p in marin],
                  'full': [p['full_C'] for p in marin],
                  'core_attention': [(6*p['core_params']+12*p['layers']*p['width']*4096)*p['tokens']/base.DEN for p in marin]}}
    local = {'olmo_macro': {k: diagnose(x, omacro) for k,x in axes['olmo'].items()},
             'olmo_c4': {k: diagnose(x, oc4) for k,x in axes['olmo'].items()},
             'marin_reproduced_c4': {k: diagnose(x,my) for k,x in axes['marin'].items()}}
    domains = []
    for key in olmo[0]['last_eval']:
        if key.startswith('eval/') and key.endswith('/CrossEntropyLoss'):
            loss = [float(p['last_eval'][key]) for p in olmo]
            domains.append({'domain': key.split('/')[1].replace('-validation',''), 'loss': loss,
                            'fits': {k:base.fit(x,loss) for k,x in axes['olmo'].items()}})
    reconstructed_macro = np.mean([d['loss'] for d in domains], axis=0)
    np.testing.assert_allclose(reconstructed_macro, omacro, atol=1e-12)
    budgets = []
    for size,nlay,d,ffn,batch,steps,total,ne in [
        (150,12,768,2048,256,8000,162e6,85e6),
        (300,16,1024,2752,256,15000,305.2e6,202.4e6),
        (600,20,1280,3456,512,13000,525e6,396.5e6),
        (1000,26,1664,4480,512,25000,1040e6,869.5e6),
        (2000,32,2048,5504,1024,24000,1820e6,1620e6)]:
        tokens = batch*steps*4096
        core = nlay*(4*d*d+3*d*ffn)
        budgets.append({'size':size,'layers':nlay,'width':d,'ffn':ffn,'batch':batch,'steps':steps,
                        'tokens_from_table7_steps':tokens, 'table8_total_parameters_rounded':total,
                        'table8_nonembedding_parameters_rounded':ne,
                        'core_parameters_from_architecture':core,
                        'tokens_per_reported_total_parameter':tokens/total,
                        'tokens_per_architectural_core_parameter':tokens/core,
                        'rounded_total_minus_core_in_vocab_matrices':(total-core)/(d*100352),
                        'formula_full_from_rounded_ne':(6*ne+12*nlay*d*4096)*tokens/base.DEN})
    # Margin of the user's reproduced baseline from its archived 0.050 formula.
    old = json.loads((base.AN/'vertikv_300m_incremental/data/baseline_loss_scaling.json').read_text())
    rx = np.array(axes['marin']['legacy'])
    ry = old['reconstruction_fit']['coefficient']*rx**old['reconstruction_fit']['exponent']
    figure_rows = []
    for placement, item in dyn.items():
        for variant, group in item['series'].items():
            for size,x,y in zip((150,300,600,1000,2000),group['compute'],group['loss']):
                figure_rows.append({'placement':placement,'variant':variant,'scale_label_m':size,'compute_from_svg':x,'loss_from_svg':y})
        b,m = item['series']['baseline'],item['series']['method']
        item['within_scale_ce_reduction_percent'] = (100*(np.asarray(b['loss'])-m['loss'])/b['loss']).tolist()
        item['recomputed_arrow'] = base.advantage(b['point_log_ols'],m['point_log_ols'],item['arrow']['loss'])
        np.testing.assert_allclose(item['recomputed_arrow']['ratio'],item['arrow']['ratio'],rtol=2e-6)
        for group in item['series'].values():
            np.testing.assert_allclose([group['point_log_ols'][k] for k in ('a','alpha')],
                                       [group['drawn_curve_fit'][k] for k in ('a','alpha')],rtol=2e-6)
    with (OUT/'dynamic_conv_fig3_vector_points.csv').open('w') as out:
        w=csv.DictWriter(out,fieldnames=figure_rows[0]);w.writeheader();w.writerows(figure_rows)
    result = {'scope': 'Slope diagnostics, not a causal training ablation. Dynamic Conv values are figure-vector extractions; local baseline values retain original provenance limits.',
              'reference_alpha':REF_ALPHA,'dynamic_conv':dyn,'axes':axes,'local':local,'olmo_domains':domains,
              'dynamic_conv_budgets':budgets,
              'rounded_dyn_qkv_equal_alpha_ratio':(2.826/2.778)**(1/.054),
              'dynamic_baseline_compute_rounding_sensitivity':base.fit(
                  [b['formula_full_from_rounded_ne'] for b in budgets],dyn['qkv']['series']['baseline']['loss']),
              'dynamic_baseline_explicit_head_sensitivity':base.fit(
                  [b['formula_full_from_rounded_ne']+6*b['width']*100352*b['tokens_from_table7_steps']/base.DEN for b in budgets],
                  dyn['qkv']['series']['baseline']['loss']),
              'marin_reproduced_loss_minus_archived_formula':(np.asarray(my)-ry).tolist(),
              'source_urls': {'paper':'https://arxiv.org/html/2606.03825v1',
                              'qkv':'https://arxiv.org/html/2606.03825v1/plot_scaling_law.svg',
                              'all_linear':'https://arxiv.org/html/2606.03825v1/plot_scaling_law_all_linear.svg'}}
    (OUT/'exponent_reference_audit.json').write_text(json.dumps(result,indent=2)+'\n')
    sources = [OUT/'audit.json', Path(__file__), base.AN/'vertikv_300m_incremental/data/baseline_loss_scaling.json',
               *[SOURCES/f'dynamic_conv_fig3_{p}.svg' for p in dyn],
               SOURCES/'dynamic_short_conv_2606.03825v1.pdf', SOURCES/'dynamic_short_conv_2606.03825v1.html']
    (OUT/'exponent_reference_sources.json').write_text(json.dumps({artifact_id(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},indent=2)+'\n')
    make_plots(result, my, omacro, oc4)
    print(json.dumps({'dynamic': {k:{'point_fits':{v:s['point_log_ols'] for v,s in d['series'].items()},'drawn_fits':{v:s['drawn_curve_fit'] for v,s in d['series'].items()},'arrow':d['arrow']} for k,d in dyn.items()},
                      'local_alpha':{k:{a:s['fit']['alpha'] for a,s in v.items()} for k,v in local.items()},
                      'anchored_olmo_small_loss_excess': local['olmo_macro']['full']['smallest_loss_excess_vs_anchored_054'],
                      'marin_formula_residual': result['marin_reproduced_loss_minus_archived_formula']},indent=2))


def make_plots(result, marin_loss, olmo_macro, olmo_c4):
    axes=result['axes']
    fig,(ax,bar)=plt.subplots(1,2,figsize=(13,5))
    dyn=result['dynamic_conv']['qkv']['series']['baseline']
    series=[('Dynamic Conv paper baseline (SVG)',dyn['compute'],dyn['loss']),
            ('OLMo baseline: macro CE',axes['olmo']['core_attention'],olmo_macro),
            ('OLMo baseline: C4-en',axes['olmo']['core_attention'],olmo_c4),
            ('Marin reproduced baseline',axes['marin']['core_attention'],marin_loss)]
    for label,x,y in series:
        x,y=np.asarray(x),np.asarray(y)
        ax.plot(x/x[0],y/y[0],marker='o',label=label)
    grid=np.geomspace(1,180,200);ax.plot(grid,grid**(-.054),ls=':',c='#222',label=r'Reference: $(C/C_0)^{-0.054}$')
    ax.set(xscale='log',yscale='log',xlabel=r'Relative compute $C/C_0$',ylabel=r'Relative loss $L/L_0$',title='Normalize away height; inspect slope')
    ax.legend(fontsize=8);ax.grid(alpha=.2)
    labels=['DynConv\nSVG fit','DynConv\n+head*','OLMo\npaper 6ND','OLMo\ncore+attn','OLMo C4\ncore+attn','Marin\ncore+attn','Marin\nfull+head']
    vals=[dyn['point_log_ols']['alpha'],result['dynamic_baseline_explicit_head_sensitivity']['alpha'],result['local']['olmo_macro']['paper']['fit']['alpha'],
          result['local']['olmo_macro']['core_attention']['fit']['alpha'],result['local']['olmo_c4']['core_attention']['fit']['alpha'],
          result['local']['marin_reproduced_c4']['core_attention']['fit']['alpha'],result['local']['marin_reproduced_c4']['full']['fit']['alpha']]
    bar.bar(np.arange(len(vals)),vals,color=['#777','#aaa','#276aa3','#276aa3','#68a1cf','#76569c','#76569c'])
    bar.axhline(.054,ls=':',c='#222');bar.set_xticks(np.arange(len(vals)),labels,fontsize=8)
    bar.set(ylabel=r'Baseline exponent $\alpha$',title='Axis and metric changes alter the slope')
    for i,v in enumerate(vals):bar.text(i,v+.001,f'{v:.4f}',ha='center',fontsize=9)
    bar.set_ylim(0,.082);bar.grid(axis='y',alpha=.2)
    fig.text(.5,.01,'Core+attention excludes the vocabulary head. *DynConv +head: conditional sensitivity using rounded Table 8 counts, not the published fit. No matched training claim.',ha='center',fontsize=8)
    fig.tight_layout(rect=(0,.05,1,1))
    for ext in ('png','pdf'):fig.savefig(OUT/f'08_baseline_exponent_reference.{ext}',dpi=180,bbox_inches='tight')
    plt.close(fig)
    ds=sorted(result['olmo_domains'],key=lambda d:d['fits']['full']['alpha'])
    fig,(ax,res)=plt.subplots(1,2,figsize=(13,5.5),gridspec_kw={'width_ratios':[1.15,1]})
    yy=np.arange(len(ds))
    ax.barh(yy,[d['fits']['full']['alpha'] for d in ds],color='#367cb0')
    ax.set_yticks(yy,[d['domain'] for d in ds],fontsize=9)
    ax.axvline(.054,color='#222',ls=':',label='Reference 0.054')
    ax.axvline(result['local']['olmo_macro']['full']['fit']['alpha'],color='#c43952',ls='--',label='Macro CE fit')
    ax.set(xlabel=r'Exponent $\alpha$ (same OLMo full-compute axis)',title='Same checkpoints; different domain slopes')
    ax.legend(fontsize=8);ax.grid(axis='x',alpha=.2)
    for label,key in [('OLMo macro','olmo_macro'),('OLMo C4-en','olmo_c4')]:
        d=result['local'][key]['full']
        res.plot([150,300,500,700],d['fixed_054_residual_loss'],marker='o',label=label)
    res.axhline(0,c='#777',lw=1);res.set(xlabel='OLMo model scale label (M)',ylabel='Observed CE minus fixed-exponent fit',title='If 0.054 is imposed, residuals are systematic')
    res.legend();res.grid(alpha=.2)
    fig.text(.5,.01,'Fixed-exponent fit still optimizes its intercept. Residuals diagnose slope mismatch, not a proven optimizer bug.',ha='center',fontsize=8)
    fig.tight_layout(rect=(0,.045,1,1))
    for ext in ('png','pdf'):fig.savefig(OUT/f'09_olmo_domain_slope_diagnostics.{ext}',dpi=180,bbox_inches='tight')
    plt.close(fig)
    fig,axs=plt.subplots(1,2,figsize=(13,5))
    for ax,placement in zip(axs,('qkv','all_linear')):
        item=result['dynamic_conv'][placement]
        for variant,color,label in [('baseline','#777','Transformer baseline'),('method','#c43952','Dynamic Conv')]:
            s=item['series'][variant];f=s['point_log_ols']
            grid=np.geomspace(min(s['compute']),max(s['compute']),200)
            ax.plot(grid,f['a']*grid**(-f['alpha']),c=color,
                    label=label+rf": $L={f['a']:.6f}C^{{-{f['alpha']:.6f}}}$")
            ax.scatter(s['compute'],s['loss'],c=color,marker='x')
        arrow=item['recomputed_arrow'];target=arrow['loss']
        ax.annotate('',xy=(arrow['baseline_compute'],target),xytext=(arrow['vertikv_compute'],target),
                    arrowprops={'arrowstyle':'<->','color':'#222'})
        ax.text(np.sqrt(arrow['baseline_compute']*arrow['vertikv_compute']),target+.07,
                f"{arrow['ratio']:.4f}×",ha='center',fontsize=11)
        ax.set(xscale='log',xlabel='Published compute (PFLOP-days)',ylabel='Nemotron validation loss',
               title='QKV placement' if placement=='qkv' else 'All-linear placement')
        ax.legend(fontsize=8);ax.grid(alpha=.2)
    fig.text(.5,.01,'Reconstructed from Fig.3 SVG, Sieberling et al. (2026), arXiv:2606.03825v1, CC BY 4.0. Extracted precision is not original-run precision.',ha='center',fontsize=8)
    fig.tight_layout(rect=(0,.05,1,1))
    for ext in ('png','pdf'):fig.savefig(OUT/f'10_dynamic_conv_fig3_reconstruction.{ext}',dpi=180,bbox_inches='tight')
    plt.close(fig)


if __name__=='__main__':main()
