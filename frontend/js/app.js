const API = '';

// ── Toast ──────────────────────────────────────────────
function toast(msg, type = 'success') {
  document.querySelectorAll('.toast').forEach(t => t.remove());
  const t = document.createElement('div');
  t.className = `toast toast-${type}`;
  t.textContent = msg;
  document.body.appendChild(t);
  setTimeout(() => t.remove(), 3000);
}

// ── HTTP helpers ───────────────────────────────────────
async function getJSON(url) {
  const res = await fetch(API + url);
  if (!res.ok) { const e = await res.json().catch(() => ({ detail: res.statusText })); throw new Error(e.detail); }
  return res.json();
}
async function postJSON(url, body) {
  const res = await fetch(API + url, {
    method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body),
  });
  if (!res.ok) { const e = await res.json().catch(() => ({ detail: res.statusText })); throw new Error(e.detail); }
  return res.json();
}
function esc(s) { const d = document.createElement('div'); d.textContent = s; return d.innerHTML; }

// ── GPU State ──────────────────────────────────────────
let gpuAvailable = false;
let gpuName = '';

async function checkGPU() {
  try {
    const info = await getJSON('/system/info');
    gpuAvailable = info.cuda_available;
    gpuName = info.gpu_name || '';
  } catch (e) { gpuAvailable = false; }
}

// ── Navigation ─────────────────────────────────────────
document.querySelectorAll('.nav-item').forEach(item => {
  item.addEventListener('click', () => {
    document.querySelectorAll('.nav-item').forEach(i => i.classList.remove('active'));
    item.classList.add('active');
    document.querySelectorAll('.page').forEach(p => p.classList.remove('active'));
    document.getElementById('page-' + item.dataset.page).classList.add('active');
    if (item.dataset.page === 'dashboard') loadProjects();
  });
});

// ── Dashboard ──────────────────────────────────────────
async function loadProjects() {
  const list = document.getElementById('project-list');
  try {
    const projects = await getJSON('/projects');
    if (!projects.length) {
      list.innerHTML = '<div class="empty-state">暂无项目，点击左侧「新建项目」开始</div>';
      return;
    }
    list.innerHTML = projects.map(p => `
      <div class="card project-card" onclick="openProject(${p.id})">
        <h3>${esc(p.name)}</h3>
        <p>${esc(p.description || '无描述')}</p>
        <p style="font-size:11px;color:#94a3b8;">${new Date(p.created_at * 1000).toLocaleString('zh-CN')}</p>
      </div>
    `).join('');
  } catch (e) { list.innerHTML = `<div class="empty-state">加载失败：${esc(e.message)}</div>`; }
}

// ── New Project ────────────────────────────────────────
document.getElementById('form-project').addEventListener('submit', async e => {
  e.preventDefault();
  const name = document.getElementById('proj-name').value.trim();
  const desc = document.getElementById('proj-desc').value.trim();
  try {
    await postJSON('/projects', { name, description: desc });
    toast('项目创建成功');
    document.getElementById('proj-name').value = '';
    document.getElementById('proj-desc').value = '';
    document.querySelector('[data-page="dashboard"]').click();
  } catch (err) { toast(err.message, 'error'); }
});

// ── Project Detail ─────────────────────────────────────
async function openProject(id) {
  await checkGPU();
  document.querySelectorAll('.nav-item').forEach(i => i.classList.remove('active'));
  document.querySelectorAll('.page').forEach(p => p.classList.remove('active'));
  const section = document.createElement('section');
  section.id = 'page-project-detail';
  section.className = 'page active';
  section.innerHTML = '<div class="loading" style="margin-top:48px;">加载项目中...</div>';
  document.querySelector('.main').appendChild(section);

  try {
    const data = await getJSON(`/projects/${id}`);
    section.innerHTML = renderProjectDetail(data, id);
    bindProjectEvents(id);
  } catch (e) {
    section.innerHTML = `<div class="card"><p style="color:#ef4444;">${esc(e.message)}</p></div>`;
  }
  document.querySelectorAll('#page-project-detail').forEach(el => { if (el !== section) el.remove(); });
}

function renderProjectDetail(data, pid) {
  return `
    <div class="page-header">
      <h2>${esc(data.project.name)}</h2>
      <button class="btn btn-outline" onclick="backToDashboard()">返回列表</button>
    </div>

    <div class="card">
      <p style="margin-bottom:4px;"><strong>描述：</strong>${esc(data.project.description || '无')}</p>
      <p style="margin-bottom:4px;"><strong>创建时间：</strong>${new Date(data.project.created_at * 1000).toLocaleString('zh-CN')}</p>
      <p><strong>已注册图像：</strong>${data.image_count} 张</p>
    </div>

    <!-- Pipeline Card -->
    <div class="card">
      <h3 style="margin-bottom:16px;">执行流水线</h3>
      <div class="form-group">
        <label>输入 TIF 影像 </label>
        <div style="display:flex;gap:8px;">
          <select id="p-src-select" style="flex:1;" onchange="onSelectImage()">
            <option value="">-- 选择已注册图像 --</option>
            ${(data.images || []).map(img => `<option value="${esc(img.path)}">${esc(img.filename)}</option>`).join('')}
          </select>
          <input type="text" id="p-src" placeholder="或直接输入 TIF 路径" style="flex:2;">
          <button type="button" class="btn btn-outline btn-sm" id="btn-browse-src">浏览</button>
        </div>
      </div>

      <div style="display:grid;grid-template-columns:1fr 1fr 1fr 1fr;gap:12px;margin-top:12px;">
        <div class="form-group">
          <label>窗口大小 (px)</label>
          <input type="number" id="p-ws" value="512" min="64" max="4096">
        </div>
        <div class="form-group">
          <label>重叠像素</label>
          <input type="number" id="p-ol" value="64" min="0" max="2048">
        </div>
        <div class="form-group">
          <label>YOLO 模型</label>
          <select id="p-model">
            <option value="yolov8n.pt">yolov8n (最快)</option>
            <option value="yolov8s.pt">yolov8s</option>
            <option value="yolov8m.pt">yolov8m</option>
          </select>
        </div>
        <div class="form-group">
          <label>推理设备</label>
          <select id="p-device">
            <option value="cpu">CPU</option>
            ${gpuAvailable ? '<option value="0">GPU</option>' : '<option value="0" disabled>GPU (未检测到)</option>'}
          </select>
        </div>
      </div>

      <div style="display:grid;grid-template-columns:1fr 1fr 2fr;gap:12px;">
        <div class="form-group">
          <label>置信度阈值</label>
          <input type="number" id="p-conf" value="0.25" min="0.01" max="1" step="0.05">
        </div>
        <div class="form-group">
          <label>IoU 阈值</label>
          <input type="number" id="p-iou" value="0.45" min="0.01" max="1" step="0.05">
        </div>
        <div class="form-group">
          <label>输出目录</label>
          <div style="display:flex;gap:8px;">
            <input type="text" id="p-out" value="tiles" placeholder="结果输出目录" style="flex:1;">
            <button type="button" class="btn btn-outline btn-sm" id="btn-browse-out">浏览</button>
          </div>
        </div>
      </div>

      <button class="btn btn-primary" id="btn-run">执行流水线</button>
      <div id="run-panel" style="display:none;margin-top:16px;"></div>
    </div>

    <!-- Image Registration Card -->
    <div class="card">
      <h3 style="margin-bottom:12px;">注册图像</h3>
      <div style="display:grid;grid-template-columns:1fr 1fr auto;gap:12px;align-items:end;">
        <div class="form-group"><label>文件名</label><input type="text" id="img-filename" placeholder="hangzhou_rgb.tif"></div>
        <div class="form-group"><label>TIF 路径</label><div style="display:flex;gap:8px;"><input type="text" id="img-path" placeholder="D:/data/hangzhou_rgb.tif" style="flex:1;"><button type="button" class="btn btn-outline btn-sm" id="btn-browse-img">浏览</button></div></div>
        <div class="form-group"><button class="btn btn-outline" id="btn-add-image">注册</button></div>
      </div>
      <div id="image-table-${pid}" style="margin-top:12px;">
        ${data.images && data.images.length
          ? `<table><thead><tr><th>文件名</th><th>路径</th></tr></thead><tbody>
              ${data.images.map(img => `<tr><td>${esc(img.filename)}</td><td style="font-size:12px;color:#64748b;">${esc(img.path)}</td></tr>`).join('')}
             </tbody></table>`
          : '<p style="color:#64748b;font-size:13px;">暂无已注册图像</p>'}
      </div>
    </div>
  `;
}

function onSelectImage() {
  const sel = document.getElementById('p-src-select');
  const inp = document.getElementById('p-src');
  if (sel && inp && sel.value) inp.value = sel.value;
}

function bindProjectEvents(pid) {
  document.getElementById('btn-browse-src').addEventListener('click', () => pickFile('p-src'));
  document.getElementById('btn-browse-out').addEventListener('click', () => pickFolder('p-out'));
  document.getElementById('btn-browse-img').addEventListener('click', () => pickFile('img-path'));

  document.getElementById('btn-add-image').addEventListener('click', async () => {
    const filename = document.getElementById('img-filename').value.trim();
    const path = document.getElementById('img-path').value.trim();
    if (!filename || !path) { toast('请填写文件名和路径', 'error'); return; }
    try {
      await postJSON('/images', { project_id: pid, filename, path, bands: 3 });
      toast('图像已注册');
      openProject(pid);
    } catch (e) { toast(e.message, 'error'); }
  });

  document.getElementById('btn-run').addEventListener('click', runPipelineSSE);
}

// ── SSE Pipeline ────────────────────────────────────────
async function runPipelineSSE() {
  const btn = document.getElementById('btn-run');
  const panel = document.getElementById('run-panel');
  const src = document.getElementById('p-src').value.trim();
  if (!src) { toast('请填写 TIF 影像路径', 'error'); return; }

  // GPU check
  const device = document.getElementById('p-device').value;
  if (device !== 'cpu' && !gpuAvailable) {
    toast('未检测到 GPU，请选择 CPU', 'error');
    return;
  }

  const outDir = document.getElementById('p-out').value.trim() || 'tiles';

  btn.disabled = true;
  btn.textContent = '执行中...';
  panel.style.display = 'block';
  panel.innerHTML = `
    <div class="progress-panel">
      ${renderStage('slice', '切片')}
      ${renderStage('annotate', 'AI 标注')}
      ${renderStage('convert', '格式转换')}
    </div>
    <div id="result-area"></div>
  `;

  try {
    const res = await fetch(API + '/pipeline/run-stream', {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        src, out_dir: outDir,
        window_size: parseInt(document.getElementById('p-ws').value) || 512,
        overlap: parseInt(document.getElementById('p-ol').value) || 64,
        model: document.getElementById('p-model').value,
        conf: parseFloat(document.getElementById('p-conf').value) || 0.25,
        iou: parseFloat(document.getElementById('p-iou').value) || 0.45,
        device,
      }),
    });
    if (!res.ok) { const err = await res.json().catch(() => ({ detail: res.statusText })); throw new Error(err.detail); }

    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    let buffer = '';
    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      const lines = buffer.split('\n'); buffer = lines.pop() || '';
      let event = '', data = '';
      for (const line of lines) {
        if (line.startsWith('event: ')) event = line.slice(7);
        else if (line.startsWith('data: ')) data = line.slice(6);
        else if (line === '' && event && data) { handleSSE(event, JSON.parse(data), outDir); event = ''; data = ''; }
      }
    }
  } catch (e) {
    document.getElementById('result-area').innerHTML = `<div class="result-error">执行失败：${esc(e.message)}</div>`;
  } finally {
    btn.disabled = false;
    btn.textContent = '执行流水线';
  }
}

function renderStage(id, label) {
  return `
    <div class="stage-row">
      <span class="stage-icon" id="icon-${id}">○</span>
      <span class="stage-label">${label}</span>
      <span class="stage-msg" id="msg-${id}">等待中...</span>
    </div>
    <div class="progress-bar-wrap"><div class="progress-bar" id="bar-${id}"></div></div>`;
}

function handleSSE(event, data, outDir) {
  if (event === 'progress') {
    const { stage, message, current, total } = data;
    const iconEl = document.getElementById('icon-' + stage);
    const msgEl = document.getElementById('msg-' + stage);
    const barEl = document.getElementById('bar-' + stage);
    if (msgEl) msgEl.textContent = message;
    if (total > 0 && barEl) barEl.style.width = Math.round((current / total) * 100) + '%';
    if (current === total && total > 0) {
      if (iconEl) { iconEl.textContent = '●'; iconEl.className = 'stage-icon done'; }
      if (barEl) barEl.style.width = '100%';
    } else if (current > 0) {
      if (iconEl) { iconEl.textContent = '◉'; iconEl.className = 'stage-icon running'; }
    }
  } else if (event === 'done') {
    const area = document.getElementById('result-area');
    if (data.status === 'no_tiles') {
      area.innerHTML = `<div class="result-box result-warn">${esc(data.message)}</div>`;
      return;
    }
    area.innerHTML = `
      <div class="result-box result-ok">
        <h4>流水线完成</h4>
        <div class="result-stats">
          <span>瓦片 <strong>${data.tile_count}</strong></span>
          <span>检测目标 <strong>${data.detection_count}</strong></span>
          <span>命中图像 <strong>${data.images_with_objects}</strong> / ${data.image_count}</span>
        </div>
        <div style="margin-top:8px;font-size:12px;color:#64748b;">
          <p>输出目录：<code>${esc(data.outputs.tiles_dir)}</code></p>
          <p>检测 JSON：<code>${esc(data.outputs.detections_json)}</code></p>
          <p>VOC：<code>${esc(data.outputs.voc_dir)}</code> | COCO：<code>${esc(data.outputs.coco_json)}</code></p>
        </div>
      </div>
      <div id="vis-section" style="margin-top:16px;"></div>`;
    // Load visualization
    loadVisualization(data.outputs.detections_json);
  } else if (event === 'error') {
    document.getElementById('result-area').innerHTML = `<div class="result-error">${esc(data.message)}</div>`;
  }
}

// ── Visualization ────────────────────────────────────────
async function loadVisualization(detPath) {
  const section = document.getElementById('vis-section');
  section.innerHTML = '<p style="color:#64748b;font-size:13px;">加载检测结果可视化...</p>';
  try {
    const dets = await getJSON('/api/detections?detections_path=' + encodeURIComponent(detPath));
    const withObj = dets.filter(d => d.boxes && d.boxes.length > 0);
    if (!withObj.length) {
      section.innerHTML = '<p style="color:#64748b;font-size:14px;">未检测到目标（所有瓦片均无检测结果）</p>';
      return;
    }
    section.innerHTML = `<h4 style="margin-bottom:12px;">检测结果预览（${withObj.length} 张图像有目标）</h4>`;
    const grid = document.createElement('div');
    grid.className = 'vis-grid';
    section.appendChild(grid);

    for (const det of withObj) {
      const card = document.createElement('div');
      card.className = 'vis-card';
      const imgPath = det.path;
      card.innerHTML = `
        <div style="position:relative;display:inline-block;">
          <img src="/api/tile-image?path=${encodeURIComponent(imgPath)}"
               style="width:256px;height:256px;object-fit:cover;border-radius:4px;"
               onload="drawBoxes(this, ${JSON.stringify(det.boxes).replace(/"/g, '&quot;')}, ${JSON.stringify(det.class_names).replace(/"/g, '&quot;')})">
        </div>
        <p style="font-size:12px;margin-top:4px;color:#64748b;">${esc(det.image)}</p>
        <p style="font-size:11px;color:#94a3b8;">${det.class_names.map((n, i) => n + ' ' + (det.scores[i]||0).toFixed(2)).join(', ')}</p>
      `;
      grid.appendChild(card);
    }
  } catch (e) {
    section.innerHTML = `<p style="color:#ef4444;">加载失败：${esc(e.message)}</p>`;
  }
}

function drawBoxes(img, boxes, classNames) {
  // Use a canvas overlay on top of the image
  const parent = img.parentElement;
  const canvas = document.createElement('canvas');
  canvas.width = img.naturalWidth || 512;
  canvas.height = img.naturalHeight || 512;
  canvas.style.cssText = 'position:absolute;left:0;top:0;width:256px;height:256px;pointer-events:none;';
  parent.appendChild(canvas);

  const ctx = canvas.getContext('2d');
  const scaleX = 256 / canvas.width;
  const scaleY = 256 / canvas.height;

  const colors = ['#ef4444','#3b82f6','#22c55e','#f59e0b','#a855f7','#ec4899'];
  boxes.forEach((box, i) => {
    const [x1, y1, x2, y2] = box;
    const color = colors[i % colors.length];
    ctx.strokeStyle = color;
    ctx.lineWidth = 2;
    ctx.strokeRect(x1 * scaleX, y1 * scaleY, (x2 - x1) * scaleX, (y2 - y1) * scaleY);
    // Label
    const name = classNames[i] || '?';
    ctx.fillStyle = color;
    ctx.font = '12px sans-serif';
    const tw = ctx.measureText(name).width;
    ctx.fillRect(x1 * scaleX, y1 * scaleY - 16, tw + 6, 16);
    ctx.fillStyle = '#fff';
    ctx.fillText(name, x1 * scaleX + 3, y1 * scaleY - 4);
  });
}

async function pickFile(targetId) {
  try {
    const res = await postJSON('/api/file-picker', { mode: 'file' });
    if (res.path) document.getElementById(targetId).value = res.path;
  } catch (e) { toast(e.message, 'error'); }
}

async function pickFolder(targetId) {
  try {
    const res = await postJSON('/api/file-picker', { mode: 'dir' });
    if (res.path) document.getElementById(targetId).value = res.path;
  } catch (e) { toast(e.message, 'error'); }
}

function backToDashboard() {
  document.querySelectorAll('#page-project-detail').forEach(el => el.remove());
  document.querySelector('[data-page="dashboard"]').click();
}

// ── Init ────────────────────────────────────────────────
document.getElementById('btn-refresh').addEventListener('click', loadProjects);
checkGPU();
loadProjects();
