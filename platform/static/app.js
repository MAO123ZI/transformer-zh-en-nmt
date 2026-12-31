/* DeepLab NMT 全栈训练平台前端逻辑（无外部依赖） */
const $ = (s, r = document) => r.querySelector(s);
const $$ = (s, r = document) => [...r.querySelectorAll(s)];

const state = {
  datasets: [],
  models: [],
  activeData: null,
  dataOffset: 0,
  dataLimit: 15,
  dataDirection: 'zh2en',
  dataStats: null,
  trainMetrics: [],
  inferResult: null,
  attnKind: 'decoder_cross',
  pollTimer: null,
};

function esc(s) {
  return String(s ?? '').replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
}
function fmt(n, d = 2) { return Number(n ?? 0).toFixed(d); }
function toast(msg) {
  const t = $('#toast');
  t.textContent = msg;
  t.classList.remove('hidden');
  clearTimeout(t._timer);
  t._timer = setTimeout(() => t.classList.add('hidden'), 3600);
}
async function api(path, opts = {}) {
  const cfg = { method: opts.method || 'GET', headers: {} };
  if (opts.body !== undefined) {
    cfg.headers['Content-Type'] = 'application/json';
    cfg.body = JSON.stringify(opts.body);
  }
  const r = await fetch(path, cfg);
  const data = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error(data.error || `请求失败 (${r.status})`);
  return data;
}
function statCard(label, value, sub = '') {
  return `<div class="stat"><div class="label">${esc(label)}</div><div class="value">${esc(value)}</div>${sub ? `<div class="sub">${esc(sub)}</div>` : ''}</div>`;
}
function showResult(sel, msg, ok = true) {
  $(sel).innerHTML = `<div class="${ok ? 'result-ok' : 'result-err'}">${esc(msg)}</div>`;
}
function optionHtml(items, valueKey, labelKey) {
  return items.map(x => `<option value="${esc(x[valueKey])}">${esc(x[labelKey])}</option>`).join('');
}

/* ---------- 导航 ---------- */
const PAGE_META = {
  hardware: ['算力概览', '自动检测本地 GPU / CPU 算力，选择最优训练设备'],
  data: ['菜单一 · 数据管理', '数据加载、数据显示、数据划分与平行语料数据增强'],
  model: ['菜单二 · 模型加载与可视化', '选择手写 Transformer 结构，加载权重并查看模块与参数'],
  train: ['菜单三 · 模型训练', '配置训练参数、断点续训，实时对比训练集与验证集损失/准确率'],
  manager: ['菜单四 · 模型管理', '保存、格式转换、上传与删除模型文件'],
  infer: ['菜单五 · 模型推理', '加载训练好的模型翻译新文本，并可视化注意力对齐'],
};
function setPage(name) {
  $$('.nav-item').forEach(b => b.classList.toggle('active', b.dataset.page === name));
  $$('.page').forEach(p => p.classList.toggle('active', p.id === 'page-' + name));
  $('#page-title').textContent = PAGE_META[name][0];
  $('#page-desc').textContent = PAGE_META[name][1];
  if (name === 'data') refreshData();
  if (name === 'model') refreshModelSelect();
  if (name === 'manager') refreshModels();
  if (name === 'infer') refreshInferSelect();
  if (name === 'train') refreshTrainSelects();
}
$$('.nav-item').forEach(b => b.addEventListener('click', () => setPage(b.dataset.page)));

/* ---------- 图形绘制 ---------- */
function prepCanvas(canvas) {
  const dpr = window.devicePixelRatio || 1;
  const rect = canvas.getBoundingClientRect();
  const w = Math.max(rect.width, 300), h = Math.max(rect.height, 120);
  canvas.width = w * dpr; canvas.height = h * dpr;
  const ctx = canvas.getContext('2d');
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, w, h);
  ctx.font = '11px "Segoe UI", "Microsoft YaHei", sans-serif';
  return { ctx, w, h };
}
function drawLineChart(canvas, series, opts = {}) {
  const { ctx, w, h } = prepCanvas(canvas);
  const pad = { l: 42, r: opts.secondary ? 44 : 16, t: 26, b: 26 };
  const cw = w - pad.l - pad.r, ch = h - pad.t - pad.b;
  const all = series.flatMap(s => s.data.map(d => d.y));
  const maxY = Math.max(opts.yMax || 0, ...all, 0.01) * 1.08;
  const maxX = Math.max(1, ...series.flatMap(s => s.data.map(d => d.x)));
  const minX = Math.min(1, ...series.flatMap(s => s.data.map(d => d.x)));

  ctx.strokeStyle = '#e8edf5'; ctx.lineWidth = 1;
  for (let i = 0; i <= 4; i++) {
    const y = pad.t + ch * i / 4;
    ctx.beginPath(); ctx.moveTo(pad.l, y); ctx.lineTo(pad.l + cw, y); ctx.stroke();
    ctx.fillStyle = '#94a3b8'; ctx.textAlign = 'right';
    ctx.fillText(fmt(maxY * (1 - i / 4), maxY > 20 ? 0 : 2), pad.l - 6, y + 4);
  }
  if (opts.secondary) {
    const sec = opts.secondary;
    const smax = Math.max(sec.yMax || 1, ...sec.data.map(d => d.y)) * 1.08;
    ctx.fillStyle = sec.color; ctx.textAlign = 'left';
    for (let i = 0; i <= 4; i++) {
      const y = pad.t + ch * i / 4;
      ctx.fillText(fmt(smax * (1 - i / 4), 0), pad.l + cw + 6, y + 4);
    }
    drawSeries(ctx, sec.data, sec.color, pad, cw, ch, minX, maxX, 1, smax, true);
  }
  series.forEach(s => drawSeries(ctx, s.data, s.color, pad, cw, ch, minX, maxX, 1, maxY, false));

  ctx.fillStyle = '#94a3b8'; ctx.textAlign = 'center';
  ctx.fillText(opts.xLabel || 'Epoch', pad.l + cw / 2, h - 5);
  // 图例
  let lx = pad.l;
  ctx.textAlign = 'left';
  [...series, ...(opts.secondary ? [opts.secondary] : [])].forEach(s => {
    ctx.fillStyle = s.color; ctx.fillRect(lx, 7, 10, 3);
    ctx.fillStyle = '#475569'; ctx.fillText(s.label, lx + 14, 12);
    lx += ctx.measureText(s.label).width + 30;
  });
  if (!series.length && !opts.secondary) {
    ctx.fillStyle = '#94a3b8'; ctx.textAlign = 'center';
    ctx.fillText('暂无数据，启动训练后实时绘制', pad.l + cw / 2, pad.t + ch / 2);
  }
}
function drawSeries(ctx, data, color, pad, cw, ch, minX, maxX, minY, maxY, dashed) {
  if (!data || !data.length) return;
  const X = x => pad.l + (x - minX) / Math.max(maxX - minX, 1) * cw;
  const Y = y => pad.t + ch - (y - minY) / Math.max(maxY - minY, 0.0001) * ch;
  ctx.strokeStyle = color; ctx.lineWidth = 2; ctx.setLineDash(dashed ? [5, 3] : []);
  ctx.beginPath();
  data.forEach((d, i) => i ? ctx.lineTo(X(d.x), Y(d.y)) : ctx.moveTo(X(d.x), Y(d.y)));
  ctx.stroke(); ctx.setLineDash([]);
  ctx.fillStyle = color;
  data.forEach(d => { ctx.beginPath(); ctx.arc(X(d.x), Y(d.y), 2.8, 0, Math.PI * 2); ctx.fill(); });
}
function drawBarChart(canvas, bins, color = '#6366f1') {
  const { ctx, w, h } = prepCanvas(canvas);
  if (!bins || !bins.length) return;
  const pad = { l: 26, r: 10, t: 10, b: 24 };
  const cw = w - pad.l - pad.r, ch = h - pad.t - pad.b;
  const mx = Math.max(...bins.map(b => b.count), 1);
  const step = cw / bins.length;
  bins.forEach((b, i) => {
    const bh = b.count / mx * ch;
    ctx.fillStyle = color;
    ctx.fillRect(pad.l + i * step + 2, pad.t + ch - bh, Math.max(step - 4, 2), bh);
    ctx.fillStyle = '#94a3b8'; ctx.textAlign = 'center';
    ctx.fillText(String(Math.round(b.from)), pad.l + i * step + step / 2, h - 7);
  });
}

/* ---------- 算力概览 ---------- */
async function loadHardware(bench = false) {
  try {
    const hw = await api('/api/hardware' + (bench ? '?benchmark=1' : ''));
    const g = hw.gpu;
    $('#hw-cards').innerHTML =
      statCard('推荐训练设备', hw.recommended_device.toUpperCase(), g.available ? g.name : '未检测到 CUDA，自动使用 CPU') +
      statCard('GPU 显存', g.available ? g.vram_gb + ' GB' : '—', 'CUDA ' + (g.cuda_version || '无')) +
      statCard('CPU 核心', hw.cpu_cores + ' 核', '内存 ' + (hw.ram_gb || '—') + ' GB') +
      statCard('FP16 加速', hw.amp_supported ? '支持' : '不支持', 'AMP 自动混合精度');
    $('#hw-env').innerHTML = [
      ['操作系统', hw.os], ['Python', hw.python_version], ['PyTorch', hw.torch_version],
      ['CUDA 版本', g.cuda_version || '—'], ['cuDNN', g.cudnn_version || '—'],
      ['GPU 数量', g.count], ['GPU 名称', g.name || '无'], ['推荐设备', hw.recommended_device],
    ].map(([k, v]) => `<div class="kv"><span>${esc(k)}</span><strong>${esc(v)}</strong></div>`).join('');
    const gb = hw.benchmark.gpu?.gflops || 0, cb = hw.benchmark.cpu?.gflops || 0;
    const mx = Math.max(gb, cb, 1);
    $('#hw-bench').innerHTML = `
      <div class="bench-bar-card"><div class="bench-title"><span>GPU (FP16 · 1024×1024)</span><b>${gb ? fmt(gb, 1) + ' GFLOPS' : '不可用'}</b></div>
        <div class="bench-track"><div class="bench-fill" style="width:${gb / mx * 100}%"></div></div></div>
      <div class="bench-bar-card"><div class="bench-title"><span>CPU (FP32 · 256×256)</span><b>${cb ? fmt(cb, 1) + ' GFLOPS' : '不可用'}</b></div>
        <div class="bench-track"><div class="bench-fill cpu" style="width:${cb / mx * 100}%"></div></div></div>
      <div class="bench-bar-card"><div class="bench-title"><span>GPU / CPU 加速比</span><b>${gb && cb ? fmt(gb / cb, 1) + ' ×' : '—'}</b></div>
        <div class="hint">${g.available ? '建议使用 CUDA + AMP 训练' : '当前仅 CPU，建议减小 batch size'}</div></div>`;
    $('#pill-device').textContent = g.available ? 'GPU · ' + g.vram_gb + 'GB' : 'CPU';
    $('#pill-device').classList.toggle('cpu', !g.available);
    $('#pill-torch').textContent = hw.torch_version;
    $('#side-device').textContent = hw.recommended_device.toUpperCase();
    if ($('#train-device').value === 'auto') {
      $$('#train-device option').forEach(o => {
        if (o.value === 'cuda') o.disabled = !g.available;
      });
    }
  } catch (e) { toast('算力检测失败: ' + e.message); }
}
$('#btn-bench').addEventListener('click', () => { toast('正在运行算力基准测试…'); loadHardware(true); });

/* ---------- 菜单一：数据管理 ---------- */
async function refreshData() {
  try {
    const d = await api('/api/datasets');
    state.datasets = d.files;
    $('#data-files').innerHTML = d.files.map(f => `
      <div class="file-item ${state.activeData === f.path ? 'active' : ''}" data-path="${esc(f.path)}">
        <div class="name"><span class="tag ${f.group}">${f.group}</span>${esc(f.name)}</div>
        <div class="meta">${(f.size / 1024).toFixed(1)} KB · ${esc(f.path)}</div>
      </div>`).join('') || '<div class="hint">未找到数据文件</div>';
    $$('#data-files .file-item').forEach(el => el.addEventListener('click', () => {
      state.activeData = el.dataset.path; state.dataOffset = 0; refreshData();
    }));
    const selOpts = d.files.map(f => ({ v: f.path, l: `${f.group.toUpperCase()} · ${f.name}` }));
    ['#split-source', '#aug-source', '#train-data', '#eval-data'].forEach(sel => {
      const el = $(sel); if (!el) return;
      const keep = el.value;
      el.innerHTML = optionHtml(selOpts, 'v', 'l');
      if (sel === '#train-data') el.insertAdjacentHTML('afterbegin', '<option value="">项目预处理缓存 (120k 句对)</option>');
      if (selOpts.some(o => o.v === keep)) el.value = keep;
      else if (sel === '#train-data') el.value = '';
    });
    if (!state.activeData && d.files.length) state.activeData = d.files[0].path;
    if (state.activeData) await loadDataDetail();
  } catch (e) { toast('数据加载失败: ' + e.message); }
}
async function loadDataDetail() {
  const path = state.activeData;
  if (!path) return;
  try {
    const [stats, page] = await Promise.all([
      api('/api/data/stats?path=' + encodeURIComponent(path)),
      api(`/api/data/samples?path=${encodeURIComponent(path)}&offset=${state.dataOffset}&limit=${state.dataLimit}&direction=${state.dataDirection}`),
    ]);
    state.dataStats = stats;
    $('#data-stats').innerHTML =
      statCard('句对总数', stats.count?.toLocaleString(), path.split('/').slice(-2).join('/')) +
      statCard('中文平均字长', fmt(stats.zh_avg_len), '最长 ' + stats.zh_max_len + ' 字') +
      statCard('英文平均词长', fmt(stats.en_avg_len), '最长 ' + stats.en_max_len + ' 词') +
      statCard('当前页', `${state.dataOffset + 1}–${Math.min(state.dataOffset + state.dataLimit, page.total)}`, '共 ' + page.total + ' 条');
    $('#data-page-info').textContent = `第 ${Math.floor(state.dataOffset / state.dataLimit) + 1} 页`;
    $('#data-table').innerHTML = `<thead><tr><th>#</th><th>中文</th><th>English</th><th>源长度</th><th>目标长度</th></tr></thead><tbody>` +
      page.rows.map(r => `<tr><td>${r.id}</td><td class="cell-zh">${esc(r.zh)}</td><td class="cell-en">${esc(r.en)}</td><td>${r.src_len}</td><td>${r.tgt_len}</td></tr>`).join('') + '</tbody>';
    drawBarChart($('#hist-zh'), stats.zh_hist || [], '#6366f1');
    drawBarChart($('#hist-en'), stats.en_hist || [], '#0ea5e9');
  } catch (e) { toast('读取数据详情失败: ' + e.message); }
}
$('#btn-refresh-data').addEventListener('click', () => { state.activeData = null; refreshData(); });
$('#data-direction').addEventListener('change', e => { state.dataDirection = e.target.value; loadDataDetail(); });
$('#btn-data-prev').addEventListener('click', () => { state.dataOffset = Math.max(0, state.dataOffset - state.dataLimit); loadDataDetail(); });
$('#btn-data-next').addEventListener('click', () => {
  if (state.dataStats && state.dataOffset + state.dataLimit < state.dataStats.count) state.dataOffset += state.dataLimit;
  loadDataDetail();
});

async function loadAugMethods() {
  const d = await api('/api/augment/methods');
  $('#aug-methods').innerHTML = Object.entries(d.methods).map(([k, v]) =>
    `<label class="check"><input type="checkbox" name="methods" value="${k}" ${k === 'word_dropout' ? 'checked' : ''} /> ${esc(v)}</label>`).join('');
}
$('#form-split').addEventListener('submit', async e => {
  e.preventDefault();
  const f = Object.fromEntries(new FormData(e.target));
  try {
    const r = await api('/api/data/split', { method: 'POST', body: {
      source: f.source, name: f.name, train_ratio: +f.train_ratio, val_ratio: +f.val_ratio, seed: +f.seed,
    }});
    showResult('#split-result', `划分完成：train ${r.counts.train} / val ${r.counts.val} / test ${r.counts.test}，已保存到 ${r.dir}`);
    toast('数据划分完成'); refreshData();
  } catch (err) { showResult('#split-result', err.message, false); }
});
async function runAug(exportFlag) {
  const f = Object.fromEntries(new FormData($('#form-aug')));
  const methods = $$('#form-aug input[name=methods]:checked').map(x => x.value);
  try {
    const r = await api('/api/data/augment', { method: 'POST', body: {
      source: f.source, methods, ratio: +f.ratio, count: +f.count, seed: +f.seed,
      name: f.name, export: exportFlag,
    }});
    const rows = (r.preview || []).map(p => `<tr><td>${esc(p.original_en || p.original_zh)}</td><td>${esc(p.src)}</td><td>${esc(p.tgt)}</td></tr>`).join('');
    const table = `<div class="table-wrap" style="margin-top:8px"><table><thead><tr><th>原句 (EN)</th><th>增强后源句</th><th>对应目标句</th></tr></thead><tbody>${rows}</tbody></table></div>`;
    showResult('#aug-result', `生成 ${r.generated} 条增强样本${r.export_path ? '，已导出到 ' + r.export_path + '（共 ' + r.total_rows + ' 条）' : ''}`);
    $('#aug-result').insertAdjacentHTML('beforeend', table);
    if (exportFlag) refreshData();
  } catch (err) { showResult('#aug-result', err.message, false); }
}
$('#btn-aug-preview').addEventListener('click', () => runAug(false));
$('#btn-aug-export').addEventListener('click', () => runAug(true));

/* ---------- 菜单二：模型加载 ---------- */
async function refreshModelSelect() {
  const d = await api('/api/models');
  state.models = d.models;
  const opts = d.models.filter(m => !m.path.includes('/exports/')).map(m => ({
    v: m.path, l: `${m.direction} · ${m.name} (${m.size_mb}MB${m.best_bleu != null ? ' · BLEU ' + m.best_bleu : ''})`,
  }));
  ['#model-select', '#convert-model', '#infer-model'].forEach(sel => {
    const el = $(sel); if (!el) return;
    const keep = el.value;
    el.innerHTML = optionHtml(opts, 'v', 'l');
    if (opts.some(o => o.v === keep)) el.value = keep;
  });
  $('#train-resume').innerHTML = '<option value="">不启用断点续训（从零开始）</option>' +
    d.models.filter(m => m.name === 'last.pt' || m.name === 'best.pt' || m.group === 'platform')
      .map(m => `<option value="${esc(m.path)}">${esc(m.path)} · epoch ${m.epoch ?? '?'} · BLEU ${m.best_bleu ?? '?'}</option>`).join('');
  return d;
}
function archSvg(cfg, params) {
  const dir = cfg.direction || 'zh2en';
  const L = cfg.n_layers || 2, H = cfg.n_heads || 4;
  return `<svg viewBox="0 0 680 250" xmlns="http://www.w3.org/2000/svg">
    <defs><marker id="arr" markerWidth="8" markerHeight="6" refX="7" refY="3" orient="auto"><path d="M0,0 L8,3 L0,6Z" fill="#64748b"/></marker></defs>
    <rect x="14" y="26" width="132" height="196" rx="10" fill="#eef2ff" stroke="#c7d2fe"/>
    <text x="80" y="48" text-anchor="middle" font-size="12" font-weight="700" fill="#4338ca">Encoder × ${L}</text>
    <rect x="28" y="62" width="104" height="30" rx="6" fill="#fff" stroke="#a5b4fc"/><text x="80" y="81" text-anchor="middle" font-size="10.5">Token + 正弦位置编码</text>
    <rect x="28" y="104" width="104" height="30" rx="6" fill="#fff" stroke="#a5b4fc"/><text x="80" y="123" text-anchor="middle" font-size="10.5">多头自注意力 (${H} heads)</text>
    <rect x="28" y="146" width="104" height="30" rx="6" fill="#fff" stroke="#a5b4fc"/><text x="80" y="165" text-anchor="middle" font-size="10.5">Pre-LN + 残差 + FFN</text>
    <text x="80" y="202" text-anchor="middle" font-size="10" fill="#6366f1">memory: (B, S, ${cfg.d_model})</text>

    <rect x="210" y="26" width="236" height="196" rx="10" fill="#ecfdf5" stroke="#a7f3d0"/>
    <text x="328" y="48" text-anchor="middle" font-size="12" font-weight="700" fill="#065f46">Decoder × ${L}</text>
    <rect x="226" y="62" width="204" height="30" rx="6" fill="#fff" stroke="#6ee7b7"/><text x="328" y="81" text-anchor="middle" font-size="10.5">Masked 多头自注意力（因果掩码）</text>
    <rect x="226" y="104" width="204" height="30" rx="6" fill="#fff" stroke="#6ee7b7"/><text x="328" y="123" text-anchor="middle" font-size="10.5">Encoder-Decoder 交叉注意力</text>
    <rect x="226" y="146" width="204" height="30" rx="6" fill="#fff" stroke="#6ee7b7"/><text x="328" y="165" text-anchor="middle" font-size="10.5">Pre-LN + 残差 + FFN</text>
    <text x="328" y="202" text-anchor="middle" font-size="10" fill="#059669">d_ff=${cfg.d_ff} · GELU</text>

    <rect x="510" y="76" width="150" height="96" rx="10" fill="#fffbeb" stroke="#fcd34d"/>
    <text x="585" y="100" text-anchor="middle" font-size="11.5" font-weight="700" fill="#b45309">输出投影 + 解码</text>
    <text x="585" y="120" text-anchor="middle" font-size="10" fill="#92400e">Linear(${cfg.d_model}→${cfg.tgt_vocab_size})</text>
    <text x="585" y="138" text-anchor="middle" font-size="10" fill="#92400e">束搜索 / 贪心解码</text>
    <text x="585" y="156" text-anchor="middle" font-size="10" fill="#92400e">${dir === 'zh2en' ? '中 → 英' : '英 → 中'}</text>

    <line x1="146" y1="118" x2="208" y2="118" stroke="#64748b" marker-end="url(#arr)"/>
    <line x1="446" y1="118" x2="508" y2="118" stroke="#64748b" marker-end="url(#arr)"/>
    <text x="340" y="240" text-anchor="middle" font-size="10.5" fill="#64748b">总参数量 ${Number(params).toLocaleString()} · 目标端嵌入与输出层权重绑定</text>
  </svg>`;
}
async function loadModelStructure() {
  const path = $('#model-select').value;
  if (!path) return;
  $('#model-load-status').textContent = '加载中…';
  try {
    const d = await api('/api/model/structure?path=' + encodeURIComponent(path));
    const c = d.config;
    $('#model-overview').innerHTML =
      statCard('可训练参数', d.total_params.toLocaleString(), d.module_count + ' 个模块') +
      statCard('编码/解码层数', c.n_layers + ' 层', c.n_heads + ' 个注意力头 · d_k=' + Math.floor(c.d_model / c.n_heads)) +
      statCard('模型维度', `d_model ${c.d_model} / d_ff ${c.d_ff}`, `最大长度 ${c.max_len}`) +
      statCard('词表大小', `${c.src_vocab_size} / ${c.tgt_vocab_size}`, `${c.direction} · ${d.tied_embeddings ? '权重绑定' : '未绑定'}`);
    $('#arch-diagram').innerHTML = archSvg(c, d.total_params);
    $('#model-config').textContent = JSON.stringify(c, null, 2) + `\n\n// 前向形状验证: src=${d.forward_test.src_shape}, tgt=${d.forward_test.tgt_shape} -> logits=${d.forward_test.logits_shape}`;
    $('#module-count').textContent = `${d.modules.length} 个模块 · 断点 epoch ${d.checkpoint.epoch ?? '—'} · 最佳 BLEU ${d.checkpoint.best_bleu ?? '—'}`;
    $('#module-table').innerHTML = `<thead><tr><th>模块名</th><th>类型</th><th>参数量</th><th>形状 / 说明</th></tr></thead><tbody>` +
      d.modules.map(m => `<tr><td><code>${esc(m.name)}</code></td><td>${esc(m.type)}</td><td>${m.params.toLocaleString()}</td><td>${esc(m.detail)}</td></tr>`).join('') + '</tbody>';
    $('#model-detail').classList.remove('hidden');
    $('#model-load-status').textContent = '加载成功';
  } catch (e) {
    $('#model-load-status').textContent = '加载失败';
    toast('模型结构解析失败: ' + e.message);
  }
}
$('#btn-load-model').addEventListener('click', loadModelStructure);

/* ---------- 菜单三：训练 ---------- */
async function refreshTrainSelects() {
  await refreshData();
  await refreshModelSelect();
}
function renderTrainStatus(s) {
  const busy = s.running;
  const label = busy ? '训练中' : s.status === 'finished' ? '已完成' : s.status === 'error' ? '异常' : s.status === 'stopped' ? '已停止' : '空闲';
  $('#side-train').textContent = label;
  $('#pill-train').textContent = label;
  $('#pill-train').classList.toggle('busy', busy);
  $('#btn-start-train').disabled = busy;
  $('#btn-stop-train').disabled = !busy;
  const m = s.metrics || [];
  state.trainMetrics = m;
  const last = m[m.length - 1] || {};
  $('#train-stats').innerHTML =
    statCard('Epoch', `${s.epoch || 0} / ${s.config?.epochs || '—'}`, s.device || '') +
    statCard('全局步数', `${s.step || 0} / ${s.total_steps || '—'}`, 'best BLEU ' + (s.best_bleu ?? '—')) +
    statCard('训练 / 验证 Loss', last.train_loss != null ? `${fmt(last.train_loss, 3)} / ${fmt(last.val_loss, 3)}` : '—', '标签平滑交叉熵') +
    statCard('验证 BLEU-4', last.val_bleu != null ? fmt(last.val_bleu, 2) : '—', last.val_acc != null ? 'Token 准确率 ' + fmt(last.val_acc, 3) : '');
  const pct = s.total_steps ? Math.min(100, (s.step / s.total_steps) * 100) : 0;
  $('#train-progress').style.width = pct + '%';
  $('#train-log').textContent = (s.logs && s.logs.length) ? s.logs.join('\n') : '等待启动训练…';
  if (s.error) $('#train-log').textContent += '\n[ERROR] ' + s.error;
  renderTrainCharts(m);
}
function renderTrainCharts(m) {
  const lossS = [
    { label: '训练集 Loss', color: '#4f46e5', data: m.map(r => ({ x: r.epoch, y: r.train_loss })) },
    { label: '验证集 Loss', color: '#f59e0b', data: m.map(r => ({ x: r.epoch, y: r.val_loss })) },
  ];
  const accS = [
    { label: '训练集 Token 准确率', color: '#059669', data: m.map(r => ({ x: r.epoch, y: r.train_acc })) },
    { label: '验证集 Token 准确率', color: '#0ea5e9', data: m.map(r => ({ x: r.epoch, y: r.val_acc })) },
  ];
  drawLineChart($('#chart-loss'), lossS, { yLabel: 'Loss' });
  drawLineChart($('#chart-acc'), accS, {
    yMax: 1,
    secondary: { label: '验证 BLEU-4 (右轴)', color: '#dc2626', data: m.map(r => ({ x: r.epoch, y: r.val_bleu })), yMax: 30 },
  });
}
$('#form-train').addEventListener('submit', async e => {
  e.preventDefault();
  const f = Object.fromEntries(new FormData(e.target));
  const body = {
    run_name: f.run_name, direction: f.direction, data_path: f.data_path, resume: f.resume,
    epochs: +f.epochs, batch_size: +f.batch_size, lr: +f.lr, optimizer: f.optimizer,
    warmup_steps: +f.warmup_steps, label_smoothing: +f.label_smoothing,
    max_len: +f.max_len, eval_samples: +f.eval_samples, beam_size: +f.beam_size,
    d_model: +f.d_model, n_heads: +f.n_heads, n_layers: +f.n_layers, d_ff: +f.d_ff,
    device: f.device, amp: !!f.amp, seed: 42,
  };
  try {
    await api('/api/train/start', { method: 'POST', body });
    toast('训练已启动');
    renderTrainStatus(await api('/api/train/status'));
    if (!state.pollTimer) state.pollTimer = setInterval(pollTraining, 1800);
  } catch (err) { toast('启动失败: ' + err.message); }
});
$('#btn-stop-train').addEventListener('click', async () => {
  try { await api('/api/train/stop', { method: 'POST', body: {} }); toast('正在安全停止训练…'); }
  catch (e) { toast(e.message); }
});
$('#btn-clear-charts').addEventListener('click', () => { state.trainMetrics = []; renderTrainCharts([]); });
$('#history-metrics').addEventListener('change', async e => {
  if (!e.target.value) return;
  const d = await api('/api/metrics?path=' + encodeURIComponent(e.target.value));
  renderTrainCharts(d.metrics || []);
});
async function pollTraining() {
  try {
    const s = await api('/api/train/status');
    renderTrainStatus(s);
    if (!s.running && state.pollTimer) {
      clearInterval(state.pollTimer); state.pollTimer = null;
      refreshModels();
      if (s.status === 'finished') toast(`训练完成，最佳 BLEU-4: ${s.best_bleu ?? '—'}`);
    }
  } catch (_) {}
}

/* ---------- 菜单四：模型管理 ---------- */
async function refreshModels() {
  const d = await api('/api/models');
  state.models = d.models;
  $('#manager-table').innerHTML = `<thead><tr><th>路径</th><th>方向</th><th>大小</th><th>最佳 BLEU</th><th>Epoch</th><th>更新时间</th><th>操作</th></tr></thead><tbody>` +
    d.models.map(m => `<tr>
      <td><code>${esc(m.path)}</code></td><td>${esc(m.direction)}</td><td>${m.size_mb} MB</td>
      <td>${m.best_bleu ?? '—'}</td><td>${m.epoch ?? '—'}</td><td>${esc(m.mtime)}</td>
      <td class="inline">
        ${m.group !== 'export' ? `<button class="btn sm" data-act="convert" data-path="${esc(m.path)}">转换</button>` : `<a class="btn sm" href="/api/download?path=${encodeURIComponent(m.path)}">下载</a>`}
        ${m.deletable ? `<button class="btn sm danger" data-act="delete" data-path="${esc(m.path)}">删除</button>` : ''}
      </td></tr>`).join('') + '</tbody>';
  $$('#manager-table [data-act]').forEach(b => b.addEventListener('click', async () => {
    const p = b.dataset.path;
    if (b.dataset.act === 'convert') {
      $('#convert-model').value = p;
      setPage('manager');
      $('#convert-model').scrollIntoView({ behavior: 'smooth', block: 'center' });
    } else {
      if (!confirm('确认删除模型文件 ' + p + '？')) return;
      try { await api('/api/models/delete', { method: 'POST', body: { path: p } }); toast('已删除'); refreshModels(); }
      catch (e) { toast(e.message); }
    }
  }));
  const exports = d.models.filter(m => m.group === 'export');
  $('#export-list').innerHTML = exports.length ? exports.map(m =>
    `<div class="file-item"><div class="name">${esc(m.name)}</div><div class="meta">${m.size_mb} MB · ${esc(m.mtime)} · <a href="/api/download?path=${encodeURIComponent(m.path)}">下载</a></div></div>`).join('')
    : '<div class="hint">尚未转换导出模型</div>';
  // 历史指标下拉
  const mf = await api('/api/metric-files');
  $('#history-metrics').innerHTML = '<option value="">选择历史指标</option>' +
    (mf.files || []).map(p => `<option value="${esc(p)}">${esc(p.split('/').slice(-2, -1)[0])}</option>`).join('');
  const prev = $('#convert-model').value;
  const opts = d.models.filter(m => !m.path.includes('/exports/')).map(m => ({ v: m.path, l: m.path }));
  $('#convert-model').innerHTML = optionHtml(opts, 'v', 'l');
  if (opts.some(o => o.v === prev)) $('#convert-model').value = prev;
}
$('#btn-refresh-models').addEventListener('click', refreshModels);
$('#btn-convert').addEventListener('click', async () => {
  try {
    const r = await api('/api/models/convert', { method: 'POST', body: {
      path: $('#convert-model').value, format: $('#convert-format').value, name: $('#convert-name').value || undefined,
    }});
    showResult('#convert-result', `转换成功：${r.path}（${r.size_mb} MB）`);
    refreshModels();
  } catch (e) { showResult('#convert-result', e.message, false); }
});
$('#model-upload').addEventListener('change', async e => {
  const file = e.target.files[0]; if (!file) return;
  try {
    const buf = await file.arrayBuffer();
    const r = await fetch('/api/models/upload?filename=' + encodeURIComponent(file.name), {
      method: 'POST', headers: { 'Content-Type': 'application/octet-stream' }, body: buf,
    }).then(res => res.json());
    if (r.error) throw new Error(r.error);
    toast('上传成功: ' + r.path); refreshModels();
  } catch (err) { toast('上传失败: ' + err.message); }
  e.target.value = '';
});

/* ---------- 菜单五：推理 ---------- */
async function refreshInferSelect() { await refreshModelSelect(); }
function renderHeatmap(title, mat, rowLabels, colLabels) {
  if (!mat || !mat.length) return `<div class="hint">${esc(title)}暂无权重</div>`;
  let html = `<div class="hint" style="margin-bottom:8px">${esc(title)} · ${mat.length} × ${mat[0].length}（颜色越深权重越高）</div>`;
  html += '<table class="heatmap"><thead><tr><th>目标 \\ 源</th>' + colLabels.map(t => `<th>${esc(t)}</th>`).join('') + '</tr></thead><tbody>';
  mat.forEach((row, i) => {
    html += `<tr><th>${esc(rowLabels[i] ?? i)}</th>` + row.map(v =>
      `<td title="${fmt(v, 4)}" style="background:rgba(79,70,229,${Math.min(0.9, v * 1.4).toFixed(3)})">${fmt(v, 2)}</td>`).join('') + '</tr>';
  });
  return html + '</tbody></table>';
}
function updateHeatmap() {
  const r = state.inferResult;
  if (!r) return;
  const cross = renderHeatmap('解码器交叉注意力 (Decoder Cross-Attention)', r.decoder_cross, r.tgt_tokens, r.src_tokens);
  const self = renderHeatmap('编码器自注意力 (Encoder Self-Attention)', r.encoder_self, r.src_tokens, r.src_tokens);
  $('#heatmap').innerHTML = state.attnKind === 'decoder_cross' ? cross : self;
}
$$('[data-attn]').forEach(b => b.addEventListener('click', () => {
  state.attnKind = b.dataset.attn;
  $$('[data-attn]').forEach(x => x.classList.toggle('active-tab', x === b));
  updateHeatmap();
}));
function syncAttentionSelectors(modelPath) {
  const m = state.models.find(x => x.path === modelPath);
  const nl = m?.config?.n_layers || 2, nh = m?.config?.n_heads || 4;
  $('#infer-layer').innerHTML = Array.from({ length: nl }, (_, i) =>
    `<option value="${i - nl}" ${i === nl - 1 ? 'selected' : ''}>第 ${i + 1} 层${i === nl - 1 ? ' (最后一层)' : ''}</option>`).join('');
  $('#infer-head').innerHTML = Array.from({ length: nh }, (_, i) => `<option value="${i}">Head ${i + 1}</option>`).join('');
}
$('#infer-model').addEventListener('change', e => syncAttentionSelectors(e.target.value));
$('#btn-infer').addEventListener('click', async () => {
  const text = $('#infer-text').value.trim();
  if (!text) return toast('请输入待翻译文本');
  try {
    const r = await api('/api/infer', { method: 'POST', body: {
      model: $('#infer-model').value, text,
      beam_size: +$('#infer-beam').value, max_len: +$('#infer-maxlen').value,
      attn_layer: +$('#infer-layer').value, attn_head: +$('#infer-head').value,
    }});
    state.inferResult = r;
    $('#infer-result').classList.remove('hidden');
    $('#infer-result').innerHTML = `<div class="meta">${r.direction === 'zh2en' ? '中译英' : '英译中'} · ${r.device} · Beam=${r.beam_size} · 耗时 ${r.elapsed_ms} ms · 平均 token 置信度 ${fmt(r.confidence, 3)}</div>
      <div class="out">${esc(r.translation)}</div>
      <div class="meta">源端 token: ${r.src_tokens.map(esc).join(' | ')}</div>`;
    updateHeatmap();
  } catch (e) { toast('推理失败: ' + e.message); }
});
$('#batch-file').addEventListener('change', async e => {
  const f = e.target.files[0]; if (!f) return;
  const txt = await f.text();
  $('#batch-text').value = txt.split(/\r?\n/).map(l => {
    try { const o = JSON.parse(l); return o.en || o.zh || l; } catch (_) { return l; }
  }).filter(Boolean).slice(0, 200).join('\n');
});
$('#btn-batch-infer').addEventListener('click', async () => {
  const texts = $('#batch-text').value.split(/\r?\n/).map(s => s.trim()).filter(Boolean);
  if (!texts.length) return toast('请输入或上传待翻译文本');
  $('#btn-batch-infer').disabled = true;
  try {
    const r = await api('/api/infer/batch', { method: 'POST', body: {
      model: $('#infer-model').value, texts, beam_size: +$('#infer-beam').value, max_len: +$('#infer-maxlen').value,
    }});
    $('#batch-table').innerHTML = `<thead><tr><th>#</th><th>输入</th><th>翻译结果</th></tr></thead><tbody>` +
      r.results.map((x, i) => `<tr><td>${i + 1}</td><td class="cell-zh">${esc(x.source)}</td><td class="cell-en">${esc(x.translation)}</td></tr>`).join('') + '</tbody>';
    toast(`批量翻译完成：${r.results.length} 条，耗时 ${r.elapsed_ms} ms`);
  } catch (e) { toast('批量推理失败: ' + e.message); }
  finally { $('#btn-batch-infer').disabled = false; }
});
$('#btn-eval').addEventListener('click', async () => {
  showResult('#eval-result', '正在使用 BLEU-4 评估，请稍候…');
  try {
    const r = await api('/api/evaluate', { method: 'POST', body: {
      model: $('#infer-model').value, data_path: $('#eval-data').value,
      samples: +$('#eval-samples').value, beam_size: +$('#eval-beam').value,
    }});
    showResult('#eval-result', `BLEU-4: ${r.bleu}（样本 ${r.samples} 条，n-gram 精度 ${r.precisions.join(' / ')}，简洁度惩罚 BP=${r.bp}）`);
  } catch (e) { showResult('#eval-result', e.message, false); }
});

/* ---------- 启动 ---------- */
async function init() {
  await Promise.all([loadHardware(), loadAugMethods(), refreshData(), refreshModelSelect()]);
  syncAttentionSelectors($('#infer-model').value);
  const s = await api('/api/train/status');
  renderTrainStatus(s);
  if (s.running) state.pollTimer = setInterval(pollTraining, 1800);
  window.addEventListener('resize', () => { renderTrainCharts(state.trainMetrics); if (state.dataStats) { drawBarChart($('#hist-zh'), state.dataStats.zh_hist || []); drawBarChart($('#hist-en'), state.dataStats.en_hist || [], '#0ea5e9'); } });
}
init().catch(e => toast('初始化失败: ' + e.message));
