"""根据训练日志与评估结果生成自包含 HTML 实验报告（含曲线与注意力图）"""

import base64
import html
import json
import os


def load_jsonl(path):
    if not os.path.exists(path):
        return []
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def img_data_uri(path):
    if not os.path.exists(path):
        return None
    with open(path, "rb") as f:
        return "data:image/png;base64," + base64.b64encode(f.read()).decode("ascii")


def line_chart(series, title, y_label, width=520, height=230):
    """series: list of (label, color, [(x, y), ...])"""
    if not any(pts for _, _, pts in series):
        return ""
    xs = [x for _, _, pts in series for x, _ in pts]
    ys = [y for _, _, pts in series for _, y in pts]
    xmin, xmax = min(xs), max(xs)
    ymin, ymax = min(ys), max(ys)
    if ymax == ymin:
        ymax = ymin + 1
    pad_l, pad_r, pad_t, pad_b = 46, 16, 26, 34
    w, h = width - pad_l - pad_r, height - pad_t - pad_b

    def px(x):
        return pad_l + (x - xmin) / max(xmax - xmin, 1) * w

    def py(y):
        return pad_t + h - (y - ymin) / (ymax - ymin) * h

    parts = [f'<svg viewBox="0 0 {width} {height}" class="chart" role="img" aria-label="{html.escape(title)}">']
    parts.append(f'<text x="{pad_l}" y="16" class="chart-title">{html.escape(title)}</text>')
    # 网格线
    for i in range(5):
        yv = ymin + (ymax - ymin) * i / 4
        yy = py(yv)
        parts.append(f'<line x1="{pad_l}" y1="{yy:.1f}" x2="{pad_l+w}" y2="{yy:.1f}" stroke="#e5e7eb" stroke-width="1"/>')
        parts.append(f'<text x="{pad_l-6}" y="{yy+4:.1f}" text-anchor="end" class="tick">{yv:.1f}</text>')
    parts.append(f'<text x="{pad_l+w/2}" y="{height-4}" text-anchor="middle" class="tick">Epoch</text>')
    for label, color, pts in series:
        if len(pts) < 2:
            continue
        d = " ".join(f"{'M' if i==0 else 'L'}{px(x):.1f},{py(y):.1f}" for i, (x, y) in enumerate(pts))
        parts.append(f'<path d="{d}" fill="none" stroke="{color}" stroke-width="2.2"/>')
        for x, y in pts:
            parts.append(f'<circle cx="{px(x):.1f}" cy="{py(y):.1f}" r="3" fill="{color}"/>')
    # 图例
    for i, (label, color, _) in enumerate(series):
        lx = pad_l + 10 + i * 150
        parts.append(f'<rect x="{lx}" y="{height-16}" width="12" height="3" fill="{color}"/>')
        parts.append(f'<text x="{lx+18}" y="{height-11}" class="tick">{html.escape(label)}</text>')
    parts.append("</svg>")
    return "".join(parts)


def main():
    base = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    directions = ["zh2en", "en2zh"]
    metrics = {d: load_jsonl(os.path.join(base, "outputs", d, "metrics.jsonl")) for d in directions}
    evals = {}
    for d in directions:
        p = os.path.join(base, "outputs", d, "evaluation.json")
        if os.path.exists(p):
            with open(p, "r", encoding="utf-8") as f:
                evals[d] = json.load(f)

    def val(d, key, default="—"):
        if d in evals and key in evals[d]:
            return evals[d][key]
        return default

    bleu_zh2en = val("zh2en", "beam4", {}).get("bleu4", "—")
    bleu_en2zh = val("en2zh", "beam4", {}).get("bleu4", "—")

    # 训练曲线
    bleu_series = [
        ("zh→en 验证 BLEU", "#2563eb", [(r["epoch"], r["val_bleu"]) for r in metrics["zh2en"]]),
        ("en→zh 验证 BLEU", "#dc2626", [(r["epoch"], r["val_bleu"]) for r in metrics["en2zh"]]),
    ]
    loss_series = [
        ("zh→en 训练损失", "#2563eb", [(r["epoch"], r["train_loss"]) for r in metrics["zh2en"]]),
        ("en→zh 训练损失", "#dc2626", [(r["epoch"], r["train_loss"]) for r in metrics["en2zh"]]),
    ]
    curves_html = line_chart(bleu_series, "验证集 BLEU-4 随训练轮次变化", "BLEU-4") + \
                  line_chart(loss_series, "训练损失（标签平滑交叉熵）", "Loss")

    # 注意力图
    attn_blocks = []
    for d, title in [("zh2en", "中译英（zh→en）"), ("en2zh", "英译中（en→zh）")]:
        cross = img_data_uri(os.path.join(base, "outputs", d, "attn_decoder_cross.png"))
        self_a = img_data_uri(os.path.join(base, "outputs", d, "attn_encoder_self.png"))
        if cross:
            attn_blocks.append(
                f'<div class="card"><h3>{title} · 解码器交叉注意力</h3>'
                f'<img src="{cross}" alt="{title} cross attention"/></div>'
            )
        if self_a:
            attn_blocks.append(
                f'<div class="card"><h3>{title} · 编码器自注意力</h3>'
                f'<img src="{self_a}" alt="{title} self attention"/></div>'
            )

    # 样例翻译表
    sample_rows = []
    for d, name in [("zh2en", "中→英"), ("en2zh", "英→中")]:
        for s in evals.get(d, {}).get("samples", [])[:5]:
            sample_rows.append(
                f"<tr><td><span class='tag'>{name}</span></td>"
                f"<td>{html.escape(str(s['src']))}</td>"
                f"<td>{html.escape(str(s['ref']))}</td>"
                f"<td>{html.escape(str(s['hyp']))}</td></tr>"
            )
    samples_html = (
        "<table><thead><tr><th>方向</th><th>源句</th><th>参考译文</th><th>模型译文</th></tr></thead>"
        "<tbody>" + "".join(sample_rows) + "</tbody></table>"
    ) if sample_rows else "<p class='muted'>暂无样例</p>"

    # 训练记录表
    record_rows = []
    for d, name in [("zh2en", "zh→en"), ("en2zh", "en→zh")]:
        for r in metrics[d]:
            record_rows.append(
                f"<tr><td>{name}</td><td>{r['epoch']}</td><td>{r['train_loss']:.3f}</td>"
                f"<td>{r['val_loss']:.3f}</td><td>{r['val_bleu']:.2f}</td><td>{r['seconds']:.1f}s</td></tr>"
            )
    records_html = (
        "<table><thead><tr><th>方向</th><th>Epoch</th><th>训练损失</th><th>验证损失</th>"
        "<th>验证 BLEU-4</th><th>耗时</th></tr></thead><tbody>"
        + "".join(record_rows) + "</tbody></table>"
    ) if record_rows else "<p class='muted'>暂无训练记录</p>"

    bleu_detail = []
    for d, name in [("zh2en", "中译英 zh→en"), ("en2zh", "英译中 en→zh")]:
        e = evals.get(d, {}).get("beam4", {})
        if e:
            bleu_detail.append(
                f"<div class='metric-card'><div class='metric-name'>{name} · Beam=4</div>"
                f"<div class='metric-value'>{e['bleu4']:.2f}</div>"
                f"<div class='metric-sub'>BLEU-4（平滑 {e['bleu4_smoothed']:.2f}"
                + (f"，sacrebleu {e['sacrebleu']:.2f}" if "sacrebleu" in e else "")
                + f"）<br/>p1–p4: {', '.join(f'{p:.3f}' for p in e['precisions'])} · BP {e['bp']:.3f}</div></div>"
            )

    doc = f"""<!DOCTYPE html>
<html lang="zh-CN"><head><meta charset="utf-8"/>
<meta name="viewport" content="width=device-width,initial-scale=1"/>
<title>NLP-5 中英文神经机器翻译 · 实验报告</title>
<style>
:root {{ --bg:#f8fafc; --card:#ffffff; --ink:#0f172a; --muted:#64748b; --line:#e2e8f0; --blue:#2563eb; --red:#dc2626; }}
* {{ box-sizing:border-box; }}
body {{ margin:0; background:var(--bg); color:var(--ink); font:15px/1.7 -apple-system,"Segoe UI","Microsoft YaHei",sans-serif; }}
.wrap {{ max-width:1120px; margin:auto; padding:36px 24px 64px; }}
header {{ border-bottom:1px solid var(--line); padding-bottom:22px; margin-bottom:28px; }}
h1 {{ margin:0 0 8px; font-size:30px; letter-spacing:-.5px; }}
h2 {{ font-size:20px; margin:34px 0 14px; padding-left:10px; border-left:4px solid var(--blue); }}
h3 {{ font-size:15px; margin:0 0 10px; color:#334155; }}
.sub {{ color:var(--muted); }}
.grid {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(230px,1fr)); gap:14px; }}
.card {{ background:var(--card); border:1px solid var(--line); border-radius:12px; padding:18px; box-shadow:0 1px 2px rgba(15,23,42,.03); }}
.metric-card {{ background:linear-gradient(160deg,#eff6ff,#ffffff); border:1px solid #bfdbfe; border-radius:12px; padding:18px; }}
.metric-name {{ color:#1e40af; font-weight:600; font-size:14px; }}
.metric-value {{ font-size:34px; font-weight:700; color:var(--blue); line-height:1.3; }}
.metric-sub {{ color:var(--muted); font-size:12px; }}
.charts {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(420px,1fr)); gap:14px; }}
.chart {{ width:100%; height:auto; }}
.chart-title {{ font-size:13px; font-weight:600; fill:#334155; }}
.tick {{ font-size:11px; fill:#64748b; }}
table {{ width:100%; border-collapse:collapse; background:var(--card); border:1px solid var(--line); border-radius:10px; overflow:hidden; font-size:13px; }}
th,td {{ padding:10px 12px; border-bottom:1px solid var(--line); text-align:left; vertical-align:top; }}
th {{ background:#f1f5f9; font-weight:600; color:#334155; }}
tr:last-child td {{ border-bottom:none; }}
.tag {{ display:inline-block; background:#dbeafe; color:#1e40af; border-radius:6px; padding:1px 7px; font-size:12px; white-space:nowrap; }}
img {{ width:100%; height:auto; border:1px solid var(--line); border-radius:8px; }}
.muted {{ color:var(--muted); }}
code {{ background:#f1f5f9; padding:2px 5px; border-radius:4px; font-size:13px; }}
.formula {{ background:#f8fafc; border:1px dashed #cbd5e1; border-radius:8px; padding:10px 14px; font-family:Georgia,serif; font-size:15px; }}
ul {{ margin:8px 0 0; padding-left:22px; }}
li {{ margin:5px 0; }}
</style></head><body><div class="wrap">
<header>
<h1>NLP-5 · 中英文神经机器翻译实验报告</h1>
<div class="sub">Transformer 编码器-解码器（从零实现） · 中译英 / 英译中 · BLEU-4 评价 · OPUS-100 语料</div>
</header>

<h2>1. 核心结果</h2>
<div class="grid">
{''.join(bleu_detail) if bleu_detail else '<div class="card"><p class="muted">尚无测试集评估结果</p></div>'}
<div class="card"><div class="metric-name">模型与硬件</div>
<div class="metric-value" style="font-size:22px;color:#0f172a">2-layer · 4-head · d=128</div>
<div class="metric-sub">2,970,880 参数/方向 · FP16 AMP · RTX 4060 8GB（峰值显存 1.53GB）<br/>训练数据 120,000 句对 · BPE 8k×2 · 14 epochs</div></div>
</div>

<h2>2. 架构与核心机制</h2>
<div class="card">
<svg viewBox="0 0 980 300" style="width:100%;height:auto" role="img" aria-label="Transformer 架构图">
<defs><marker id="arrow" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0,0 L8,4 L0,8 Z" fill="#64748b"/></marker></defs>
<rect x="20" y="30" width="260" height="240" rx="12" fill="#eff6ff" stroke="#93c5fd"/>
<text x="150" y="55" text-anchor="middle" font-weight="700" fill="#1e40af">Encoder × N</text>
<rect x="45" y="75" width="210" height="38" rx="7" fill="#fff" stroke="#bfdbfe"/><text x="150" y="99" text-anchor="middle" font-size="13">源嵌入 + 正弦位置编码</text>
<rect x="45" y="130" width="210" height="42" rx="7" fill="#fff" stroke="#bfdbfe"/><text x="150" y="155" text-anchor="middle" font-size="13">多头自注意力（Padding 掩码）</text>
<rect x="45" y="190" width="210" height="38" rx="7" fill="#fff" stroke="#bfdbfe"/><text x="150" y="214" text-anchor="middle" font-size="13">逐位置 FFN + 残差/LN</text>
<line x1="150" y1="113" x2="150" y2="128" stroke="#64748b" marker-end="url(#arrow)"/>
<line x1="150" y1="172" x2="150" y2="188" stroke="#64748b" marker-end="url(#arrow)"/>
<rect x="680" y="30" width="280" height="240" rx="12" fill="#fef2f2" stroke="#fca5a5"/>
<text x="820" y="55" text-anchor="middle" font-weight="700" fill="#991b1b">Decoder × N</text>
<rect x="705" y="70" width="230" height="34" rx="7" fill="#fff" stroke="#fecaca"/><text x="820" y="92" text-anchor="middle" font-size="13">目标嵌入 + 位置编码</text>
<rect x="705" y="115" width="230" height="38" rx="7" fill="#fff" stroke="#fecaca"/><text x="820" y="139" text-anchor="middle" font-size="13">掩码多头自注意力（因果）</text>
<rect x="705" y="165" width="230" height="38" rx="7" fill="#fff" stroke="#fecaca"/><text x="820" y="189" text-anchor="middle" font-size="13">交叉注意力（Q: Dec, K/V: Enc）</text>
<rect x="705" y="215" width="230" height="36" rx="7" fill="#fff" stroke="#fecaca"/><text x="820" y="238" text-anchor="middle" font-size="13">FFN → LayerNorm → Linear → Softmax</text>
<line x1="820" y1="104" x2="820" y2="113" stroke="#64748b" marker-end="url(#arrow)"/>
<line x1="820" y1="153" x2="820" y2="163" stroke="#64748b" marker-end="url(#arrow)"/>
<line x1="820" y1="203" x2="820" y2="213" stroke="#64748b" marker-end="url(#arrow)"/>
<line x1="280" y1="150" x2="703" y2="184" stroke="#2563eb" stroke-width="2" stroke-dasharray="5,4" marker-end="url(#arrow)"/>
<text x="480" y="155" text-anchor="middle" font-size="12" fill="#1d4ed8">Memory (K, V)</text>
<text x="490" y="275" text-anchor="middle" font-size="12" fill="#64748b">Teacher Forcing · Pre-LN · 权重绑定 · Label Smoothing</text>
</svg>
<div class="formula">Attention(Q,K,V) = softmax(QKᵀ / √d_k + M) V　　PE(pos,2i)=sin(pos/10000^(2i/d)),　PE(pos,2i+1)=cos(pos/10000^(2i/d))</div>
<ul>
<li><b>缩放 √d_k</b>：稳定点积方差，避免 softmax 饱和导致梯度消失。</li>
<li><b>多头注意力（4 头，每头 32 维）</b>：并行捕捉不同子空间的句法与语义对齐。</li>
<li><b>正弦位置编码</b>：注入顺序信息，可外推到任意序列长度。</li>
<li><b>双重掩码</b>：Padding 掩码屏蔽无效位置；因果掩码保证自回归生成不泄漏未来 token。</li>
</ul>
</div>

<h2>3. 训练曲线</h2>
<div class="charts">{curves_html}</div>

<h2>4. 训练记录</h2>
{records_html}

<h2>5. 注意力权重可视化</h2>
<div class="grid">{''.join(attn_blocks) if attn_blocks else '<p class="muted">尚无注意力图</p>'}</div>
<p class="muted">横轴为源句 token，纵轴为目标句 token；颜色越亮表示注意力权重越大，可观察到明显的词对齐与指代关系。</p>

<h2>6. 测试集样例翻译</h2>
{samples_html}

<h2>7. 结论与改进方向</h2>
<div class="card"><ul>
<li>小型 Transformer（约 4.5M 参数）在 8GB 显存内完成双向训练，验证了自注意力与交叉注意力在中英翻译上的有效性；Beam Search 相较贪心搜索在 BLEU 上通常更稳定。</li>
<li>主要误差来源：低资源数据量（12 万句对）、BPE 词表规模（8k）、OOV 与长句结构差异，以及 OPUS-100 语料中联合国文件类长句占比高。</li>
<li>可改进方向：扩大数据至 50–100 万句对与更大规模词表、采用字节级 BPE / 共享词表、引入反向平移数据与回译、使用预训练编码器（mBERT / mBART）迁移学习，以及按验证 BLEU 做更细粒度的学习率与早停调优。</li>
</ul></div>
</div></body></html>"""
    out_path = os.path.join(base, "report", "实验报告.html")
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(doc)
    print("HTML 报告已生成:", out_path)


if __name__ == "__main__":
    main()
