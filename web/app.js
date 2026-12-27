import { PointCloudViewer } from './viewer3d.js';

const $ = (id) => document.getElementById(id);

const viewer = new PointCloudViewer($('gl-canvas'));
const worker = new Worker('./worker.js?v=pcc7fix1');
worker.onerror = (err) => {
  state.busy = false;
  setStatus(`Worker 読み込みエラー: ${err.message || 'script error'}`, 'err');
  updateButtons();
};

const state = {
  wasmReady: false,
  busy: false,
  profileId: 0, // 0=max, 1=fast, 2=gpu
  filename: null,
  inputBuf: null, // Uint8Array
  pcc3Buf: null,
  restoredBuf: null,
  restoredExt: '.ply',
  lastPcc3Sha: '',
  pendingAutoRun: false,
};

function fmtBytes(n) {
  if (n < 1024) return `${n} B`;
  if (n < 1048576) return `${(n / 1024).toFixed(1)} KB`;
  return `${(n / 1048576).toFixed(2)} MB`;
}

function setStatus(text, cls = '') {
  const bar = $('status-bar');
  bar.className = 'status-bar' + (cls ? ' ' + cls : '');
  $('status-text').textContent = text;
}

function updateButtons() {
  const isPcc3 = state.filename && state.filename.toLowerCase().endsWith('.pcc3');
  $('btn-run').disabled = !state.wasmReady || state.busy || !state.inputBuf;
  $('btn-run').textContent = isPcc3
    ? '展開＆検査を実行 (Unpack .pcc3)'
    : '圧縮 → 復元 → ビット一致検証を実行';
  $('btn-dl-pcc3').disabled = !state.pcc3Buf;
  $('btn-dl-restored').disabled = !state.restoredBuf;
  $('btn-dl-input').disabled = !state.inputBuf;
}

function triggerDownload(u8, name) {
  const blob = new Blob([u8], { type: 'application/octet-stream' });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = name;
  a.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

function copyText(text, btn) {
  if (!text) return;
  navigator.clipboard?.writeText(text).then(() => {
    const old = btn.textContent;
    btn.textContent = 'Copied';
    setTimeout(() => (btn.textContent = old), 1100);
  });
}

function updateCrossCheck() {
  const raw = $('cross-sha').value.trim().toLowerCase();
  const badge = $('cross-badge');
  if (!raw || !state.lastPcc3Sha) {
    badge.textContent = '';
    badge.className = 'cross-badge';
    return;
  }
  if (state.lastPcc3Sha.startsWith(raw) && raw.length >= 8) {
    badge.textContent = 'EXACT MATCH (WASM == Expected)';
    badge.className = 'cross-badge ok';
  } else {
    badge.textContent = 'MISMATCH';
    badge.className = 'cross-badge err';
  }
}

function renderResult(res, previewXyz, previewRgb, previewCount) {
  viewer.setPoints(new Float32Array(previewXyz), new Uint8Array(previewRgb), previewCount);
  viewer.resetCamera();

  $('hud-engine').textContent = res.engine || `PCC3 v${res.version || 4} (${res.profile})`;
  $('hud-pts').textContent = `${res.points.toLocaleString()} pts (preview ${previewCount.toLocaleString()})`;
  if (res.bbox) {
    const b = res.bbox;
    $('viewer-bbox').textContent =
      `BBox X[${b[0].toFixed(2)}, ${b[3].toFixed(2)}] Y[${b[1].toFixed(2)}, ${b[4].toFixed(2)}] Z[${b[2].toFixed(2)}, ${b[5].toFixed(2)}]`;
  }

  $('kpi-bpp').textContent = `${res.bpp.toFixed(4)} bpp`;
  $('kpi-bpp-sub').textContent = res.mode === 'compress'
    ? `G ${res.geom_bpp.toFixed(3)} / A ${res.attr_bpp.toFixed(3)}`
    : `source: ${res.source_kind} (${res.geom_repr})`;

  if (res.mode === 'compress') {
    $('kpi-size').textContent = `${res.ratio.toFixed(2)}×`;
    $('kpi-size-sub').textContent = `${fmtBytes(res.orig_bytes)} → ${fmtBytes(res.pcc3_bytes)}`;
    const decMps = res.dec_ms > 0 ? (res.points / (res.dec_ms * 1000)).toFixed(2) : '-';
    $('kpi-time').textContent = `${res.enc_ms.toFixed(1)} / ${res.dec_ms.toFixed(1)} ms`;
    $('kpi-time-sub').textContent = `Enc / Dec (${decMps} M pts/s in WASM)`;
  } else {
    $('kpi-size').textContent = fmtBytes(res.pcc3_bytes);
    $('kpi-size-sub').textContent = `→ ${fmtBytes(res.restored_bytes)} (${res.restored_ext})`;
    const decMps = res.dec_ms > 0 ? (res.points / (res.dec_ms * 1000)).toFixed(2) : '-';
    $('kpi-time').textContent = `${res.dec_ms.toFixed(1)} ms`;
    $('kpi-time-sub').textContent = `WASM Decode (${decMps} M pts/s)`;
  }

  // Verification badge
  const vb = $('verify-banner');
  if (res.mode === 'compress') {
    $('kpi-ver').textContent = res.verified ? 'EXACT OK' : 'FAIL';
    $('kpi-ver-sub').textContent = res.verify_mode;
    if (res.verified) {
      vb.className = 'verify-banner ' + (res.eps > 0 ? 'warn' : 'ok');
      const rawTag = res.raw_bytes_identical ? ' · RAW FILE SHA-256 100% 一致' : '';
      $('verify-title').textContent = (res.eps > 0 ? 'BOUNDED-ERROR VERIFIED' : 'VERIFIED · BIT-EXACT ROUND-TRIP') + rawTag;
    } else {
      vb.className = 'verify-banner fail';
      $('verify-title').textContent = 'VERIFICATION FAILED';
    }
    $('verify-detail').textContent = res.verify_note;
  } else {
    $('kpi-ver').textContent = res.exact ? 'LOSSLESS' : 'BOUNDED';
    $('kpi-ver-sub').textContent = `${res.chunks} chunk(s)`;
    vb.className = 'verify-banner ok';
    $('verify-title').textContent = `UNPACKED PCC3 v${res.version} ARCHIVE`;
    $('verify-detail').textContent = `${res.points.toLocaleString()} points restored to ${res.restored_ext}`;
  }

  // Bit breakdown bar
  if (res.mode === 'compress' && res.bpp > 0) {
    const gPct = Math.max(0, Math.min(100, (res.geom_bpp / res.bpp) * 100));
    const aPct = Math.max(0, Math.min(100 - gPct, (res.attr_bpp / res.bpp) * 100));
    const hPct = Math.max(0, 100 - gPct - aPct);
    $('bar-g').style.width = `${gPct}%`;
    $('bar-a').style.width = `${aPct}%`;
    $('bar-h').style.width = `${hPct}%`;
    $('leg-g').textContent = `Geom ${res.geom_bpp.toFixed(3)} bpp`;
    $('leg-a').textContent = `Attr ${res.attr_bpp.toFixed(3)} bpp`;
    $('leg-h').textContent = `Hdr/Footer ${res.hdr_bpp.toFixed(3)} bpp`;
  } else {
    $('bar-g').style.width = '100%';
    $('bar-a').style.width = '0%';
    $('bar-h').style.width = '0%';
    $('leg-g').textContent = `Total ${res.bpp.toFixed(3)} bpp`;
    $('leg-a').textContent = '';
    $('leg-h').textContent = '';
  }

  // Columns table
  const tbody = $('col-tbody');
  tbody.innerHTML = '';
  (res.columns || []).forEach((c) => {
    const tr = document.createElement('tr');
    const cbpp = (c.bytes && res.points) ? (c.bytes * 8 / res.points).toFixed(3) : '—';
    const csz = c.bytes ? fmtBytes(c.bytes) : '—';
    tr.innerHTML = `<td class="mono">${c.name}</td><td class="mono">${c.ftype}</td><td class="num">${csz}</td><td class="num">${cbpp}</td>`;
    tbody.appendChild(tr);
  });

  // SHA-256 digests
  state.lastPcc3Sha = res.pcc3_sha256 || '';
  $('sha-input').textContent = res.input_sha256 || '— (decompressed from .pcc3)';
  $('sha-pcc3').textContent = res.pcc3_sha256 || '—';
  $('sha-restored').textContent = res.restored_sha256 || '—';
  $('cli-cmd').textContent = res.cli_cmd || `pcc3 unpack archive.pcc3 restored${res.restored_ext}`;
  updateCrossCheck();
}

function runProcess() {
  if (!state.wasmReady || state.busy || !state.inputBuf) return;
  state.busy = true;
  state.pcc3Buf = null;
  state.restoredBuf = null;
  updateButtons();

  const isPcc3 = state.filename.toLowerCase().endsWith('.pcc3');
  const copy = new Uint8Array(state.inputBuf);
  if (isPcc3) {
    setStatus('WebAssembly で .pcc3 を展開中...', 'busy');
    worker.postMessage({ type: 'decompress', buffer: copy.buffer }, [copy.buffer]);
  } else {
    const orderFree = $('chk-orderfree').checked;
    const eps = Math.max(0, parseFloat($('inp-eps').value) || 0);
    setStatus(`WebAssembly で圧縮・往復検証中 (${state.filename})...`, 'busy');
    worker.postMessage(
      {
        type: 'compress',
        filename: state.filename,
        profileId: state.profileId,
        orderFree,
        eps,
        buffer: copy.buffer,
      },
      [copy.buffer]
    );
  }
}

function setInputFile(filename, u8) {
  state.filename = filename;
  state.inputBuf = u8;
  state.pcc3Buf = null;
  state.restoredBuf = null;
  $('file-chip').classList.remove('hidden');
  $('file-chip-name').textContent = filename;
  $('file-chip-size').textContent = fmtBytes(u8.length);
  updateButtons();
}

worker.onmessage = (ev) => {
  const msg = ev.data;
  if (msg.type === 'ready') {
    state.wasmReady = true;
    setStatus('PCC4 WebAssembly エンジン準備完了 (Pure-Integer Deterministic)', 'ok');
    updateButtons();
    // Auto-load sample 1 (KITTI 64ch SensorLattice) so the page immediately showcases live 3D + SHA-256!
    loadSample(1, true);
    return;
  }
  if (msg.type === 'sample_done') {
    const u8 = new Uint8Array(msg.buffer);
    setInputFile(msg.filename, u8);
    // Apply recommended preset
    const profMap = { max: 0, fast: 1, gpu: 2 };
    setProfile(profMap[msg.meta.recommended_profile] ?? 0);
    $('chk-orderfree').checked = !!msg.meta.recommended_order_free;
    $('inp-eps').value = '0';
    state.busy = false;
    updateButtons();
    if (state.pendingAutoRun) {
      state.pendingAutoRun = false;
      runProcess();
    }
    return;
  }
  if (msg.type === 'compress_done') {
    state.busy = false;
    state.pcc3Buf = new Uint8Array(msg.pcc3);
    state.restoredBuf = new Uint8Array(msg.restored);
    state.restoredExt = msg.res.restored_ext || '.ply';
    renderResult(msg.res, msg.previewXyz, msg.previewRgb, msg.previewCount);
    setStatus(`完了: ${msg.res.bpp.toFixed(4)} bpp (${msg.res.ratio.toFixed(2)}×) · 往復検証 ${msg.res.verified ? 'EXACT OK' : 'NG'}`, msg.res.verified ? 'ok' : 'err');
    updateButtons();
    return;
  }
  if (msg.type === 'decompress_done') {
    state.busy = false;
    state.restoredBuf = new Uint8Array(msg.restored);
    state.restoredExt = msg.res.restored_ext || '.ply';
    renderResult(msg.res, msg.previewXyz, msg.previewRgb, msg.previewCount);
    setStatus(`展開完了: ${msg.res.points.toLocaleString()} pts (${msg.res.dec_ms.toFixed(1)} ms)`, 'ok');
    updateButtons();
    return;
  }
  if (msg.type === 'error') {
    state.busy = false;
    setStatus(`エラー: ${msg.message}`, 'err');
    updateButtons();
  }
};

function setProfile(id) {
  state.profileId = id;
  document.querySelectorAll('.seg-btn').forEach((b) => {
    b.classList.toggle('active', Number(b.dataset.prof) === id);
  });
}

function loadSample(id, autoRun = true) {
  if (!state.wasmReady || state.busy) return;
  state.busy = true;
  state.pendingAutoRun = autoRun;
  document.querySelectorAll('.sample-btn').forEach((b) => {
    b.classList.toggle('active', Number(b.dataset.sample) === id);
  });
  setStatus('組み込みベンチマーク点群をローカル生成中...', 'busy');
  updateButtons();
  worker.postMessage({ type: 'sample', sampleId: id });
}

// Event wiring
document.querySelectorAll('.seg-btn').forEach((b) => {
  b.addEventListener('click', () => setProfile(Number(b.dataset.prof)));
});
document.querySelectorAll('.sample-btn').forEach((b) => {
  b.addEventListener('click', () => loadSample(Number(b.dataset.sample), true));
});

const dz = $('dropzone');
const fi = $('file-input');
dz.addEventListener('click', () => fi.click());
dz.addEventListener('dragover', (e) => { e.preventDefault(); dz.classList.add('dragover'); });
dz.addEventListener('dragleave', () => dz.classList.remove('dragover'));
dz.addEventListener('drop', (e) => {
  e.preventDefault();
  dz.classList.remove('dragover');
  if (e.dataTransfer.files.length) handleFile(e.dataTransfer.files[0]);
});
fi.addEventListener('change', () => {
  if (fi.files.length) handleFile(fi.files[0]);
});

async function handleFile(file) {
  document.querySelectorAll('.sample-btn').forEach((b) => b.classList.remove('active'));
  const ab = await file.arrayBuffer();
  setInputFile(file.name, new Uint8Array(ab));
  if (file.name.toLowerCase().endsWith('.pcc3')) {
    runProcess();
  } else {
    setStatus(`読込完了: ${file.name} (${fmtBytes(ab.byteLength)}) — 設定を選んで実行してください`, '');
  }
}

$('btn-run').addEventListener('click', runProcess);
$('btn-dl-pcc3').addEventListener('click', () => {
  if (!state.pcc3Buf) return;
  const stem = (state.filename || 'cloud').replace(/\.[^.]+$/, '');
  triggerDownload(state.pcc3Buf, `${stem}.pcc3`);
});
$('btn-dl-restored').addEventListener('click', () => {
  if (!state.restoredBuf) return;
  const stem = (state.filename || 'cloud').replace(/\.[^.]+$/, '');
  triggerDownload(state.restoredBuf, `${stem}_restored${state.restoredExt}`);
});
$('btn-dl-input').addEventListener('click', () => {
  if (!state.inputBuf) return;
  triggerDownload(state.inputBuf, state.filename || 'input.ply');
});

$('copy-in').addEventListener('click', (e) => copyText($('sha-input').textContent, e.target));
$('copy-pcc3').addEventListener('click', (e) => copyText($('sha-pcc3').textContent, e.target));
$('copy-rest').addEventListener('click', (e) => copyText($('sha-restored').textContent, e.target));
$('copy-cli').addEventListener('click', (e) => copyText($('cli-cmd').textContent, e.target));
$('cross-sha').addEventListener('input', updateCrossCheck);

$('pt-size').addEventListener('input', (e) => { viewer.pointSize = parseFloat(e.target.value); });
$('btn-rot').addEventListener('click', () => {
  viewer.autoRotate = !viewer.autoRotate;
  $('btn-rot').textContent = viewer.autoRotate ? '自動回転: ON' : '自動回転: OFF';
});
$('btn-reset-cam').addEventListener('click', () => viewer.resetCamera());

$('btn-theme').addEventListener('click', () => {
  const isLight = document.body.classList.toggle('light');
  viewer.setTheme(isLight);
  $('btn-theme').textContent = isLight ? '🌙 Dark' : '☀️ Light';
});

setStatus('WebAssembly エンジンを読み込み中...', 'busy');
worker.postMessage({ type: 'init' });
