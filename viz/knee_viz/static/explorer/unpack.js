/* Opens the compressed block of one body (viewers/payload.py, Pack): 16-bit numbers, differences along the last axis,
   low bytes before high bytes, deflated. */
'use strict';

async function inflate(base64) {
  const packed = dec(base64, Uint8Array);
  const stream = new Blob([packed]).stream().pipeThrough(new DecompressionStream('deflate'));
  return new Uint8Array(await new Response(stream).arrayBuffer());
}

/* {shape, P: length of the last axis, data}: value (r, p) of the flattened leading axes is data[r * P + p]. */
function unpackArray(bytes, [offset, shape, step, middle]) {
  const n = shape.reduce((a, b) => a * b, 1), P = shape[shape.length - 1];
  const data = step ? new Float32Array(n) : new Uint16Array(n);
  for (let start = 0; start < n; start += P) {
    let sum = 0;
    for (let i = start; i < start + P; i++) {
      sum = (sum + bytes[offset + i] + 256 * bytes[offset + n + i]) & 0xffff;
      if (!step) data[i] = sum;
      else { const q = sum >= 0x8000 ? sum - 0x10000 : sum; data[i] = q === -0x8000 ? NaN : middle + q * step; }
    }
  }
  return {shape, P, data};
}

const row = (a, r) => a.data.subarray(r * a.P, (r + 1) * a.P);

async function openBody(pack) {   // name -> array, each unpacked when first asked for
  const bytes = await inflate(pack.data), done = {};
  return name => done[name] || (done[name] = unpackArray(bytes, pack.index[name]));
}
