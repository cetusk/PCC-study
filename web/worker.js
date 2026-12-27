// PCC4 WebAssembly Worker (runs off main thread; zero COOP/COEP headers required)
const WASM_VER = 'pcc7fix1';
importScripts(`./wasm/pcc4_wasm.js?v=${WASM_VER}`);

let wasmReady = null;

function getWasm() {
  if (!wasmReady) {
    wasmReady = createPcc4Wasm({
      locateFile: (path) => `./wasm/${path}?v=${WASM_VER}`,
    });
  }
  return wasmReady;
}

async function sha256Hex(u8) {
  const hashBuf = await crypto.subtle.digest('SHA-256', u8);
  const arr = new Uint8Array(hashBuf);
  let hex = '';
  for (let i = 0; i < arr.length; i++) {
    hex += arr[i].toString(16).padStart(2, '0');
  }
  return hex;
}

function readJson(M) {
  return JSON.parse(M.UTF8ToString(M._pcc4_get_json_ptr()));
}

function copyU8(M, ptr, len) {
  const out = new Uint8Array(len);
  if (len > 0) out.set(M.HEAPU8.subarray(ptr, ptr + len));
  return out;
}

function copyF32(M, ptr, count) {
  const out = new Float32Array(count);
  if (count > 0) {
    const start = ptr >> 2;
    out.set(M.HEAPF32.subarray(start, start + count));
  }
  return out;
}

self.onmessage = async (ev) => {
  const msg = ev.data;
  try {
    const M = await getWasm();

    if (msg.type === 'init') {
      self.postMessage({ type: 'ready' });
      return;
    }

    if (msg.type === 'sample') {
      const ok = M._pcc4_generate_sample(msg.sampleId);
      const meta = readJson(M);
      if (!ok || !meta.ok) throw new Error(meta.error || 'Sample generation failed');
      const buf = copyU8(M, M._pcc4_get_sample_ptr(), M._pcc4_get_sample_len());
      const sha = await sha256Hex(buf);
      self.postMessage(
        { type: 'sample_done', meta, filename: meta.filename, sha256: sha, buffer: buf.buffer },
        [buf.buffer]
      );
      return;
    }

    if (msg.type === 'compress') {
      const inU8 = new Uint8Array(msg.buffer);
      const inSha = await sha256Hex(inU8);
      const ptr = M._pcc4_alloc(inU8.length);
      M.HEAPU8.set(inU8, ptr);
      const ok = M.ccall(
        'pcc4_compress', 'number',
        ['number', 'number', 'string', 'number', 'number', 'number'],
        [ptr, inU8.length, msg.filename, msg.profileId, msg.orderFree ? 1 : 0, msg.eps || 0.0]
      );
      M._pcc4_free(ptr);
      const res = readJson(M);
      if (!ok || !res.ok) throw new Error(res.error || 'Compression failed');

      const pcc3 = copyU8(M, M._pcc4_get_pcc3_ptr(), M._pcc4_get_pcc3_len());
      const restored = copyU8(M, M._pcc4_get_restored_ptr(), M._pcc4_get_restored_len());
      const pcnt = M._pcc4_get_preview_cnt();
      const xyz = copyF32(M, M._pcc4_get_preview_xyz(), pcnt * 3);
      const rgb = copyU8(M, M._pcc4_get_preview_rgb(), pcnt * 3);

      const [pcc3Sha, restoredSha] = await Promise.all([sha256Hex(pcc3), sha256Hex(restored)]);
      res.input_sha256 = inSha;
      res.pcc3_sha256 = pcc3Sha;
      res.restored_sha256 = restoredSha;
      res.raw_bytes_identical = (inSha === restoredSha);

      self.postMessage(
        {
          type: 'compress_done',
          res,
          pcc3: pcc3.buffer,
          restored: restored.buffer,
          previewXyz: xyz.buffer,
          previewRgb: rgb.buffer,
          previewCount: pcnt,
        },
        [pcc3.buffer, restored.buffer, xyz.buffer, rgb.buffer]
      );
      return;
    }

    if (msg.type === 'decompress') {
      const inU8 = new Uint8Array(msg.buffer);
      const pcc3Sha = await sha256Hex(inU8);
      const ptr = M._pcc4_alloc(inU8.length);
      M.HEAPU8.set(inU8, ptr);
      const ok = M._pcc4_decompress(ptr, inU8.length);
      M._pcc4_free(ptr);
      const res = readJson(M);
      if (!ok || !res.ok) throw new Error(res.error || 'Decompression failed');

      const restored = copyU8(M, M._pcc4_get_restored_ptr(), M._pcc4_get_restored_len());
      const pcnt = M._pcc4_get_preview_cnt();
      const xyz = copyF32(M, M._pcc4_get_preview_xyz(), pcnt * 3);
      const rgb = copyU8(M, M._pcc4_get_preview_rgb(), pcnt * 3);
      const restoredSha = await sha256Hex(restored);

      res.pcc3_sha256 = pcc3Sha;
      res.restored_sha256 = restoredSha;

      self.postMessage(
        {
          type: 'decompress_done',
          res,
          restored: restored.buffer,
          previewXyz: xyz.buffer,
          previewRgb: rgb.buffer,
          previewCount: pcnt,
        },
        [restored.buffer, xyz.buffer, rgb.buffer]
      );
      return;
    }
  } catch (err) {
    self.postMessage({ type: 'error', message: err && err.message ? err.message : String(err) });
  }
};
