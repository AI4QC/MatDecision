"""Render the research plan into a self-contained HTML file and a print PDF."""
from pathlib import Path
import argparse
import html
import os
import re
import subprocess

import markdown
from markdown.extensions.toc import slugify_unicode
from bs4 import BeautifulSoup
import pymupdf


FLOW = '''<figure class="workflow" aria-label="先测纯决策模型，再研究 GNN 融合">
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 760 360" role="img">
<title>两阶段实验路线</title>
<defs><marker id="arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M 0 0 L 10 5 L 0 10 z" fill="#5a7584"/></marker></defs>
<rect x="1" y="1" width="758" height="358" rx="14" fill="#f5f8fa" stroke="#d8e4e9"/>
<g font-family="Noto Sans CJK SC, sans-serif" fill="#163c4b">
<text x="26" y="34" font-size="17" font-weight="700">阶段 A · 不接入 GNN，先形成独立结果</text>
<text x="26" y="62" font-size="13">共同输入：性质问题与候选类别；共同协议：训练、验证、校准与测试划分</text>
<g fill="#fff" stroke="#9bb8c4">
<rect x="26" y="86" width="150" height="76" rx="8"/>
<rect x="207" y="86" width="150" height="76" rx="8"/>
<rect x="388" y="86" width="150" height="76" rx="8"/>
<rect x="569" y="86" width="165" height="76" rx="8"/>
</g>
<g font-size="14" text-anchor="middle">
<text x="101" y="116">晶体结构</text><text x="101" y="140">组成／紧凑描述</text>
<text x="282" y="116">纯决策模型</text><text x="282" y="140">零样本 → 微调</text>
<text x="463" y="116">类别概率</text><text x="463" y="140">原始与校准评测</text>
<text x="651" y="116">纯模型结论</text><text x="651" y="140">精度 · 可信度 · 成本</text>
</g>
<text x="26" y="219" font-size="17" font-weight="700">阶段 B · 加入几何表示，检验增量价值</text>
<g fill="#e5f2ee" stroke="#7da89b">
<rect x="26" y="241" width="220" height="77" rx="8"/>
<rect x="270" y="241" width="220" height="77" rx="8"/>
<rect x="514" y="241" width="220" height="77" rx="8"/>
</g>
<g font-size="14" text-anchor="middle">
<text x="136" y="271">独立 GNN → F1 拼接</text><text x="136" y="296">→ F2 图 token 融合</text>
<text x="380" y="271">与纯模型、GNN 对照</text><text x="380" y="296">同时核算新数据适配成本</text>
<text x="624" y="271">校准与风险筛选</text><text x="624" y="296">有证据后扩展性质／F3</text>
</g>
<text x="26" y="344" font-size="12" fill="#5a7584">所有性能与显存数字均待目标 RTX 4090 实测；本图表示拟开展的实验。</text>
</g>
<g stroke="#5a7584" stroke-width="2" fill="none" marker-end="url(#arrow)">
<path d="M176 124H200"/><path d="M357 124H381"/><path d="M538 124H562"/>
<path d="M651 162V183H136V233"/>
<path d="M246 280H263"/><path d="M490 280H507"/>
</g></svg>
<figcaption>先建立纯模型的能力与成本边界，再判断几何融合是否值得。</figcaption></figure>'''

CSS = '''
:root{--ink:#183340;--muted:#647883;--line:#d9e4e9;--accent:#13776c;--paper:#fff;--bg:#f1f5f7}
*{box-sizing:border-box}html{scroll-behavior:smooth;scroll-padding-top:30px}
body{margin:0;color:var(--ink);background:var(--bg);font-family:"Noto Sans CJK SC","Microsoft YaHei",sans-serif;font-size:15px;line-height:1.85}
a{color:#14776b;text-decoration:none;border-bottom:1px solid #b3d8cf}a:hover{color:#084f49;border-bottom-color:#14776b}
.layout{display:grid;grid-template-columns:255px minmax(0,1000px);gap:28px;max-width:1340px;margin:0 auto;padding:32px 28px}
aside{position:sticky;top:25px;align-self:start;max-height:94vh;overflow:auto;font-size:12px;padding:12px 8px 12px 0}
.brand{font-size:13px;letter-spacing:2px;font-weight:700;color:var(--accent);margin-bottom:18px}
aside ul{list-style:none;padding-left:12px;margin:7px 0}aside>div>ul{padding-left:0}aside a{border:0;color:#435c69;display:block;padding:3px 0;line-height:1.6}
aside .toc ul ul ul{display:none}.actions{display:flex;gap:10px;margin-top:22px;align-items:center;flex-wrap:wrap}
button,.file-link{font:inherit;font-size:12px;padding:7px 13px;border:1px solid #bfd2d8;background:#fff;border-radius:6px;color:#244957;cursor:pointer}
main{background:var(--paper);padding:48px 52px;min-width:0;border:1px solid var(--line);border-radius:12px;box-shadow:0 12px 45px #28445308}
.eyebrow{color:var(--accent);letter-spacing:3px;font-size:12px;font-weight:700;margin:0 0 10px}
h1{font-size:31px;line-height:1.45;letter-spacing:-.6px;margin:0 0 20px;color:#123442}
.hero{border-bottom:2px solid #1a7a6d;padding-bottom:28px;margin-bottom:28px}.meta{color:var(--muted);font-size:12px}
.tags{display:flex;gap:8px;flex-wrap:wrap;margin:16px 0 0}.tag{background:#eaf5f1;color:#176d62;font-size:12px;padding:4px 11px;border-radius:4px}
h2{font-size:24px;margin:52px 0 20px;padding-top:14px;border-top:1px solid var(--line);line-height:1.5;color:#123442}
h3{font-size:19px;margin:29px 0 13px;color:#176e65;line-height:1.5}h4{font-size:16px;margin:24px 0 12px;line-height:1.55}
p{margin:12px 0;overflow-wrap:anywhere}strong{font-weight:700}li{margin:6px 0;overflow-wrap:anywhere}ul,ol{padding-left:1.7em}
table{border-collapse:collapse;width:100%;table-layout:fixed;margin:18px 0;font-size:12.5px;line-height:1.65}th,td{text-align:left;vertical-align:top;padding:10px 9px;border:1px solid var(--line);overflow-wrap:anywhere;word-break:normal}
th{background:#e9f1f4;color:#234d5d;font-weight:700}tbody tr:nth-child(even){background:#f8fafb}
code{font-family:"DejaVu Sans Mono","Noto Sans CJK SC",monospace;font-size:.84em;background:#edf3f5;padding:1px 3px;border-radius:3px;overflow-wrap:anywhere;word-break:break-all}
pre{white-space:pre-wrap;overflow-wrap:anywhere;word-break:break-all;background:#f3f6f8;border:1px solid #dce5ea;border-left:3px solid #79a7b4;padding:14px 17px;font-size:12px;line-height:1.6}
pre code{background:none;padding:0;font-size:inherit}blockquote{margin:15px 0;padding:8px 18px;border-left:3px solid #80b5a9;background:#f0f7f4}
.workflow{margin:23px 0}.workflow svg{display:block;width:100%;height:auto}.workflow figcaption{font-size:12px;text-align:center;color:var(--muted);margin-top:8px}
.refs{font-size:12px;line-height:1.75}.refs li{margin-bottom:12px}.print-toc{display:none}
@media(max-width:1000px){.layout{display:block;padding:16px}aside{position:static;max-height:none;padding:8px 6px 18px}aside .toc{display:none}.brand{margin-bottom:3px}.actions{margin-top:9px}main{padding:30px 22px}h1{font-size:25px}h2{font-size:21px}table{font-size:11px}}
@page{size:A4;margin:17mm 17mm 18mm;@top-left{content:"MATDECISION  /  研究计划";font-family:"Noto Sans CJK SC",sans-serif;font-size:8pt;color:#71818a}@bottom-left{content:"2026-09-30 · 计划阶段，尚未开展训练";font-family:"Noto Sans CJK SC",sans-serif;font-size:8pt;color:#71818a}@bottom-right{content:counter(page) " / " counter(pages);font-size:8pt;color:#71818a}}
@page:first{@top-left{content:none}}
@media print{
 body{background:white;font-size:9.6pt;line-height:1.65;color:#183340}.layout{display:block;margin:0;padding:0}aside{display:none}main{border:0;border-radius:0;box-shadow:none;padding:0}
 h1{font-size:23pt;line-height:1.45}.hero{padding:18mm 0 8mm;margin-bottom:8mm}.eyebrow{font-size:10pt}.meta,.tag{font-size:8pt}.tags{gap:6px}
 h2{font-size:17pt;break-before:page;margin:0 0 6mm;padding-top:3mm;bookmark-level:1}h3{font-size:12.5pt;margin:7mm 0 3mm;bookmark-level:2}h4{font-size:10.5pt;margin:6mm 0 3mm;bookmark-level:3}h1{bookmark-level:none}
 h2,h3,h4{break-after:avoid}p,li{orphans:3;widows:3}p{margin:3mm 0}li{margin:1.5mm 0}
 table{font-size:8pt;line-height:1.5;margin:4mm 0;break-inside:auto}th,td{padding:2.3mm 2mm}thead{display:table-header-group}tr{break-inside:avoid}
 code{font-size:.84em}pre{font-size:7.8pt;line-height:1.5;padding:3mm;break-inside:avoid}pre code{font-size:inherit}
 .workflow{break-inside:avoid;margin:5mm 0}.workflow figcaption{font-size:8pt}.refs{font-size:8.3pt}.refs li{margin-bottom:3mm;break-inside:avoid}
 .stage-delivery,.table-block,.compact-table{break-inside:avoid}.refs-heading{break-before:auto;margin-top:8mm}
 a{border:0;color:#126b65}.print-toc{display:block;margin-top:7mm;font-size:9pt}.print-toc p{margin:1.5mm 0}.print-toc a{display:block;padding:1mm 0}.print-toc a::after{content:leader('.') target-counter(attr(href),page)}
}
'''


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    args = parser.parse_args()
    source = args.source.resolve()
    raw = source.read_text()
    title = raw.splitlines()[0].removeprefix("# ")
    body = raw.split("\n", 1)[1]
    assert len(re.findall(r"```mermaid\n", body)) == 1
    body = re.sub(r"```mermaid\n.*?```", FLOW, body, flags=re.S)
    md = markdown.Markdown(extensions=["tables", "fenced_code", "toc", "sane_lists"],
                           extension_configs={"toc": {"toc_depth": "2-3", "slugify": slugify_unicode}})
    rendered = md.convert(body)
    soup = BeautifulSoup(rendered, "html.parser")
    refs_header = soup.find_all("h2")[-1]
    refs_header["class"] = ["refs-heading"]
    refs_list = refs_header.find_next_sibling("ol")
    refs_list["class"] = ["refs"]
    stage_heading = next(h for h in soup.find_all("h3") if h.get_text().startswith("4.7"))
    stage_table = stage_heading.find_next_sibling("table")
    stage_box = soup.new_tag("div", attrs={"class": "stage-delivery"})
    stage_heading.insert_before(stage_box)
    stage_box.append(stage_heading.extract())
    stage_box.append(stage_table.extract())
    for table in soup.find_all("table"):
        if len(table.find_all("tr")) <= 11:
            table["class"] = table.get("class", []) + ["compact-table"]
    # Keep the short classification comparison and its introduction on one page.
    for heading in list(soup.find_all("h4")):
        if heading.get_text() not in {
            "JARVIS 官方分类记录：第一批的直接目标", "必须建立的对照"
        }:
            continue
        table = heading.find_next_sibling("table")
        block = soup.new_tag("div", attrs={"class": "table-block"})
        heading.insert_before(block)
        current = heading
        while current is not None:
            following = current.next_sibling
            block.append(current.extract())
            if current is table:
                break
            current = following
    toc_entries = ''.join(f'<p><a href="#{h["id"]}">{html.escape(h.get_text())}</a></p>' for h in soup.find_all("h2"))
    intro = soup.find("h2")
    nav = BeautifulSoup(f'<div class="print-toc"><strong>阅读顺序</strong>{toc_entries}</div>', "html.parser")
    intro.insert_before(nav)
    out_html = source.with_suffix(".html")
    out_pdf = source.with_suffix(".pdf")
    document = f'''<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<meta name="description" content="面向自有材料数据的单卡 GNN 与决策模型研究计划：先测纯模型，再验证融合的精度、速度与概率可靠性。">
<meta name="author" content="MatDecision"><title>{html.escape(title)}</title><style>{CSS}</style></head>
<body><div class="layout"><aside><div class="brand">MATDECISION</div><div class="meta">研究计划 · 2026.09.30</div>
{md.toc}<div class="actions"><button onclick="window.print()">打印 / 保存 PDF</button><a class="file-link" href="{out_pdf.name}">PDF 文件</a><a class="file-link" href="{source.name}">Markdown</a></div></aside>
<main><header class="hero"><p class="eyebrow">材料性质 · 概率决策 · 单卡适配</p><h1>{html.escape(title)}</h1>
<p class="meta">研究设计与实施计划 · 2026 年 9 月 30 日修订</p><div class="tags"><span class="tag">RTX 4090 · 24GB</span><span class="tag">先纯模型，再 GNN 融合</span><span class="tag">准确 · 快速 · 概率可信</span></div></header>
{soup}</main></div></body></html>'''
    out_html.write_text(document)
    subprocess.run(["weasyprint", str(out_html), str(out_pdf)], check=True)
    # WeasyPrint resolves local anchors to absolute file paths. Keep file links
    # relative so the exported plan remains portable with its companion files.
    temporary_pdf = out_pdf.with_suffix(".portable.pdf")
    repository = Path(__file__).resolve().parents[1]
    with pymupdf.open(out_pdf) as pdf:
        for page in pdf:
            for link in page.get_links():
                if link.get("kind") == pymupdf.LINK_LAUNCH:
                    linked_file = Path(link["file"])
                    if linked_file.is_absolute():
                        if not linked_file.resolve().is_relative_to(repository):
                            raise ValueError("PDF link points outside the repository")
                        link["file"] = Path(os.path.relpath(linked_file, out_pdf.parent)).as_posix()
                        page.update_link(link)
        pdf.save(temporary_pdf, garbage=4, deflate=True)
    temporary_pdf.replace(out_pdf)
    print(out_html)
    print(out_pdf)


if __name__ == "__main__":
    main()
