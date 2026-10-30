"""Rebuild the 2026-10-30 geometry/MatText plan as portable HTML and PDF.

Install requirements-docs.txt; run from any directory. No training dependencies.
"""
from pathlib import Path
import html
import os
import subprocess
import markdown
from markdown.extensions.toc import TocExtension, slugify_unicode
from bs4 import BeautifulSoup
import pymupdf

CSS = '''
:root{--ink:#192c3c;--muted:#607181;--accent:#176b80;--line:#d7e1e7;--pale:#eef5f7}
*{box-sizing:border-box}html{scroll-behavior:smooth}body{margin:0;background:#f2f5f7;color:var(--ink);font:15px/1.8 "Noto Sans CJK SC","Noto Sans",sans-serif}
.layout{max-width:1280px;margin:0 auto;display:grid;grid-template-columns:245px minmax(0,1fr);gap:30px;padding:32px 24px}
aside{position:sticky;top:25px;align-self:start;font-size:13px;max-height:92vh;overflow:auto}aside h2{font-size:14px;margin:0 0 10px}aside ul{padding-left:16px}aside li{margin:8px 0}aside ul ul{display:none}aside a{text-decoration:none}
main{background:white;border:1px solid var(--line);padding:42px 46px;min-width:0;border-radius:10px}
.meta{font-size:12px;color:var(--muted);letter-spacing:.03em}.downloads{display:flex;gap:18px;flex-wrap:wrap;margin:8px 0 20px;font-size:13px}
h1{font-size:28px;line-height:1.5;margin:0 0 22px;letter-spacing:.015em}h2{font-size:21px;line-height:1.5;margin:32px 0 15px;border-bottom:2px solid var(--line);padding-bottom:8px}h3{font-size:17px;line-height:1.5;margin:25px 0 12px}
p{margin:12px 0}a{color:var(--accent);text-underline-offset:3px;overflow-wrap:anywhere}strong{font-weight:700}blockquote{margin:16px 0;padding:10px 16px;border-left:3px solid var(--accent);background:var(--pale);color:#425969}blockquote p{margin:0}
table{border-collapse:collapse;width:100%;margin:20px 0;font-size:13px;line-height:1.65;table-layout:fixed}th,td{padding:9px 10px;border:1px solid var(--line);vertical-align:top;overflow-wrap:anywhere}th{background:var(--pale);text-align:left;font-weight:700}tbody tr:nth-child(even){background:#f8fafb}table code{font-size:11px;word-break:break-all}
code{font:0.86em/1.6 "DejaVu Sans Mono",monospace;background:#f0f4f6;padding:1px 3px;border-radius:3px;overflow-wrap:anywhere;word-break:break-word}pre{white-space:pre-wrap}li{margin:7px 0}ol,ul{padding-left:24px}
@media(max-width:900px){.layout{display:block;padding:12px}aside{position:static;max-height:none;margin-bottom:20px}main{padding:25px 20px}h1{font-size:24px}table{font-size:12px}th,td{padding:7px 6px}}
@page{size:A4;margin:17mm 16mm 17mm;@top-left{content:"MatDecision · 研究计划与调研";font:8pt "Noto Sans CJK SC";color:#607181}@top-right{content:"2026-10-30 · 单卡 48GB";font:8pt "Noto Sans CJK SC";color:#607181}@bottom-left{content:"2026-10-30 进度核查与实验提案";font:8pt "Noto Sans CJK SC";color:#607181}@bottom-right{content:counter(page) " / " counter(pages);font:8pt "Noto Sans CJK SC";color:#607181}}
@media print{body{background:white;font-size:9.5pt;line-height:1.7}.layout{display:block;padding:0;max-width:none}aside,.downloads{display:none}main{border:0;border-radius:0;padding:0}.meta{font-size:8pt;margin-bottom:8pt}h1{font-size:21pt;line-height:1.45;margin:0 0 14pt}h2{font-size:14pt;margin:21pt 0 10pt;padding-bottom:5pt;break-after:avoid}h3{font-size:11pt;margin:15pt 0 7pt;break-after:avoid}p{margin:8pt 0;orphans:3;widows:3}table{font-size:8pt;line-height:1.55;margin:11pt 0}th,td{padding:5pt 6pt}table code{font-size:7pt}thead{display:table-header-group}tr{break-inside:avoid}blockquote{break-inside:avoid;padding:7pt 10pt;margin:10pt 0}li{margin:5pt 0;orphans:2;widows:2}a{text-decoration:none;color:#176b80}code{font-size:7.6pt}table.compact{break-inside:avoid}}

@media print{h2{break-before:page;margin-top:0}h2:first-of-type{break-before:auto}.refs{font-size:8.2pt}.core-matrix{break-inside:avoid}table{font-size:7.8pt}}
'''


def main():
    root = Path(__file__).resolve().parents[1]
    source = root/'docs/plans/2026-10-30-coordinate-information-and-gnn-complementarity.zh-CN.md'
    converter = markdown.Markdown(extensions=['tables','fenced_code','sane_lists',TocExtension(toc_depth='2-2',slugify=slugify_unicode)])
    soup = BeautifulSoup(converter.convert(source.read_text()),'html.parser')
    title = soup.h1.get_text(' ',strip=True)
    for table in soup.find_all('table'):
        if len(table.find_all('tr')) <= 5: table['class']=['compact']
    heading=next(x for x in soup.find_all('h3') if x.get_text().startswith('5.1'))
    table=heading.find_next_sibling('table')
    block=soup.new_tag('section',attrs={'class':'core-matrix'})
    heading.insert_before(block);block.append(heading.extract());block.append(table.extract())
    next(x for x in soup.find_all('h3') if x.get_text().startswith('4.2'))['style']='break-before:page'
    soup.find_all('h2')[-1].find_next_sibling('ol')['class']=['refs']
    out_html=source.with_suffix('.html');out_pdf=source.with_suffix('.pdf')
    out_html.write_text(f'''<!doctype html>
    <html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>{html.escape(title)}</title><style>{CSS}</style></head>
    <body><div class="layout"><aside aria-label="文档目录"><h2>目录</h2>{converter.toc}</aside><main>
    <div class="meta">MATDECISION · 2026-10-30 · 单卡 48GB · 当前进度与下一步实验</div>
    <nav class="downloads"><a href="{out_pdf.name}">PDF</a><a href="{source.name}">Markdown</a><button onclick="window.print()">打印</button></nav>
    {soup}</main></div></body></html>''')
    subprocess.run(['weasyprint',str(out_html),str(out_pdf)],check=True)
    tmp=out_pdf.with_suffix('.portable.pdf')
    with pymupdf.open(out_pdf) as doc:
        for page in doc:
            for link in page.get_links():
                if link.get('kind')==pymupdf.LINK_LAUNCH:
                    p=Path(link['file'])
                    if p.is_absolute():
                        assert p.resolve().is_relative_to(root)
                        link['file']=os.path.relpath(p,out_pdf.parent);page.update_link(link)
        doc.set_metadata({'title':title,'author':'MatDecision','subject':'当前进度核查、NCS 阅读与坐标/几何互补性实验计划','keywords':'MatDecision, atomic coordinates, GNN, 48GB'})
        doc.save(tmp,garbage=4,deflate=True)
        print('pages',len(doc))
    tmp.replace(out_pdf)
    print(out_html.relative_to(root));print(out_pdf.relative_to(root))


if __name__ == "__main__":
    main()
