#!/usr/bin/env python3
"""Render the local Markdown report with embedded SVG math, entirely offline."""
import base64
import hashlib
import html
import io
import json
import re
from pathlib import Path
from artifact_paths import artifact_id, artifact_path, levanter_source, repo_path, supplementary_path

import matplotlib
matplotlib.use('Agg')
from matplotlib.font_manager import FontProperties
from matplotlib.mathtext import math_to_image
from markdown_it import MarkdownIt

OUT = Path(__file__).resolve().parent
DOC = OUT.parent / 'VERTIKV_SCALING_TECHNICAL_REPORT.md'


def main():
    text = DOC.read_text()
    fragments = {}
    equations = []
    inputs = {artifact_id(DOC): hashlib.sha256(DOC.read_bytes()).hexdigest()}

    def math_fragment(tex, display):
        tex = ' '.join(tex.split())
        stream = io.BytesIO()
        math_to_image('$'+tex+'$', stream, prop=FontProperties(size=19 if display else 13),
                      format='svg', color='#172538')
        encoded = base64.b64encode(stream.getvalue()).decode()
        image = f'<img class="math-{("display" if display else "inline")}" src="data:image/svg+xml;base64,{encoded}" alt="{html.escape(tex,quote=True)}">'
        if display:
            image = f'<div class="equation">{image}<details><summary>复制公式源码</summary><code>{html.escape(tex)}</code></details></div>'
        token = f'FORMULAPLACEHOLDER{len(fragments):04d}END'
        fragments[token] = image
        equations.append({'tex':tex,'display':display})
        return '\n\n'+token+'\n\n' if display else token

    # Fenced command examples are preserved byte-for-byte, not treated as math.
    pieces = re.split(r'(^```[^\n]*\n.*?^```[^\n]*$)', text, flags=re.M|re.S)
    for i in range(0,len(pieces),2):
        pieces[i] = re.sub(r'^\$\$[ \t]*\n(.*?)^\$\$[ \t]*$',
                           lambda m: math_fragment(m.group(1),True),pieces[i],flags=re.M|re.S)
        pieces[i] = re.sub(r'(?<!\$)\$([^$\n]+)\$(?!\$)',
                           lambda m: math_fragment(m.group(1),False),pieces[i])
    body = MarkdownIt('commonmark', {'html':True}).enable('table').render(''.join(pieces))
    for token, fragment in fragments.items():
        body = body.replace('<p>'+token+'</p>',fragment).replace(token,fragment)

    def embed_image(match):
        relative = html.unescape(match.group(1))
        if relative.startswith('data:'):
            return match.group(0)
        if relative.startswith(('http:', 'https:')):
            raise ValueError('Reading edition must not fetch remote images: '+relative)
        path = DOC.parent / relative
        data = path.read_bytes()
        inputs[artifact_id(path)] = hashlib.sha256(data).hexdigest()
        mime = {'.png':'image/png','.svg':'image/svg+xml','.jpg':'image/jpeg'}[path.suffix]
        return f'src="data:{mime};base64,{base64.b64encode(data).decode()}"'
    body = re.sub(r'src="([^"]+)"',embed_image,body)
    toc = []
    def heading(match):
        level,content = match.groups()
        anchor = 'section-'+str(len(toc)+1)
        toc.append(f'<li class="level-{level}"><a href="#{anchor}">{content}</a></li>')
        return f'<h{level} id="{anchor}">{content}</h{level}>'
    body = re.sub(r'<h([23])>(.*?)</h\1>',heading,body)
    body = body.replace('<table>','<div class="table-wrap"><table>').replace('</table>','</table></div>')
    output = '''<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>VertiKV 技术分析 · 离线阅读版</title><style>
:root{color-scheme:light}*{box-sizing:border-box}body{margin:0;background:#f3f5f8;color:#263445;font:17px/1.85 system-ui,"Noto Sans CJK SC","Microsoft YaHei",sans-serif}
main{max-width:1120px;margin:32px auto;padding:40px 56px;background:white;border-radius:12px}h1{font-size:30px;line-height:1.45}h2{font-size:25px;border-top:1px solid #dce2eb;padding-top:28px;margin-top:45px}h3{font-size:21px;margin-top:32px}p{margin:15px 0}a{color:#245e9a;text-decoration:none}a:hover{text-decoration:underline}strong{font-weight:650;color:#172538}
img:not(.math-inline):not(.math-display){max-width:100%;height:auto}img.math-inline{height:1.4em;width:auto;vertical-align:-.24em}img.math-display{max-width:none;height:auto;min-height:25px}.equation{padding:22px 26px;margin:18px 0;background:#f7f9fc;border-left:3px solid #587fa8;overflow-x:auto;text-align:center}.equation details{font-size:12px;text-align:right;color:#697b8e;margin-top:8px}.equation details code{white-space:pre-wrap;font-size:12px}summary{cursor:pointer}
code{font:14px/1.5 ui-monospace,monospace;background:#f0f3f7;padding:2px 5px;border-radius:3px;overflow-wrap:anywhere}pre{background:#f0f3f7;padding:16px;overflow:auto}pre code{white-space:pre;overflow-wrap:normal;padding:0}.table-wrap{overflow-x:auto;margin:18px 0}table{border-collapse:collapse;width:100%;font-size:14px;line-height:1.65}th,td{border:1px solid #dde3eb;padding:10px 12px;text-align:left;min-width:70px}th{background:#edf2f7;color:#1c3550}tr:nth-child(even){background:#fafbfd}ul,ol{padding-left:26px}li{margin:8px 0}nav{background:#f7f9fc;padding:16px 24px;border-radius:8px}nav ul{list-style:none;padding:0}nav .level-3{padding-left:20px;font-size:14px}.notice{font-size:14px;color:#60758a}
@media(max-width:700px){main{padding:24px 18px;margin:0;border-radius:0}body{font-size:16px}h1{font-size:25px}.equation{padding:16px 10px}th,td{padding:8px}}
@media print{body{background:white;font-size:11pt}main{margin:0;padding:0;max-width:none}nav,.equation details{display:none}.equation{break-inside:avoid}img{break-inside:avoid}h2,h3{break-after:avoid}a{color:inherit}table{font-size:9pt}}
</style></head><body><main><p class="notice">离线阅读版 · 公式已排版为矢量图，可展开复制源码 · 实验结果未改动</p>
<nav><details><summary>目录</summary><ul>''' + ''.join(toc) + '</ul></details></nav>' + body + '</main></body></html>\n'
    assert 'FORMULAPLACEHOLDER' not in output and '\\[' not in output
    assert not re.search(r'src="https?://',output)
    destination = DOC.with_suffix('.html')
    destination.write_text(output)
    manifest = {'source':artifact_id(DOC),'output':artifact_id(destination),
                'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                'output_sha256':hashlib.sha256(destination.read_bytes()).hexdigest(),
                'inputs':inputs,'equations':equations,
                'display_equations':sum(e['display'] for e in equations),
                'inline_equations':sum(not e['display'] for e in equations),
                'network_assets':False}
    (OUT/'report_rendering_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(json.dumps({k:v for k,v in manifest.items() if k not in ('inputs','equations')},indent=2))


if __name__=='__main__':main()
