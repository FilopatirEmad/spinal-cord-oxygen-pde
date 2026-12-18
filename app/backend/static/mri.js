const $ = (id) => document.getElementById(id);
const st = { sess: "", sag: null, sec: null, pts: [], strokes: [], source: "paint", preset: null, has: [], res: null, busy: false };
const f32 = (b) => { const s = atob(b), u = new Uint8Array(s.length); for (let i = 0; i < s.length; i++) u[i] = s.charCodeAt(i); return new Float32Array(u.buffer); };
async function api(url, body) {
  const r = await fetch(url, body === undefined ? {} : { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
  const j = await r.json().catch(() => ({})); if (!r.ok) throw new Error(j.detail || r.statusText); return j;
}
const say = (id, t, err) => { const e = $(id); e.textContent = t; e.classList.toggle("err", !!err); };
const lerp = (a, b, t) => a + (b - a) * t;
function viridis(t) { t = Math.min(1, Math.max(0, t)); const s = [[68,1,84],[59,82,139],[33,145,140],[94,201,98],[253,231,37]], x = t * 4, i = Math.min(3, Math.floor(x)), f = x - i; return s[i].map((c, k) => lerp(c, s[i+1][k], f)); }
function heat(t) { t = Math.min(1, Math.max(0, t)); const s = [[20,10,40],[140,30,110],[235,90,60],[250,200,110],[252,248,220]], x = t * 4, i = Math.min(3, Math.floor(x)), f = x - i; return s[i].map((c, k) => lerp(c, s[i+1][k], f)); }
// draw a (ny,nx) array with +V (ventral) up; cv.width/height = grid size
function paint(cv, vals, ny, nx, fn, mask) {
  cv.width = nx; cv.height = ny; const g = cv.getContext("2d"), im = g.createImageData(nx, ny);
  for (let r = 0; r < ny; r++) for (let c = 0; c < nx; c++) {
    const v = vals[r * nx + c], o = ((ny - 1 - r) * nx + c) * 4;
    if (mask && !mask[r * nx + c]) { im.data.set([20, 20, 20, 255], o); continue; }
    const [R, G, B] = fn(v); im.data.set([R, G, B, 255], o);
  }
  g.putImageData(im, 0, 0);
}
function outline(cv, mask, ny, nx, col, level, p) {
  const g = cv.getContext("2d"); g.fillStyle = col;
  const get = (r, c) => (r < 0 || c < 0 || r >= ny || c >= nx) ? false : (p ? p[r * nx + c] < level : mask[r * nx + c] > 0.5);
  for (let r = 0; r < ny; r++) for (let c = 0; c < nx; c++) {
    if (p && !(mask[r * nx + c] > 0.5)) continue;
    if (get(r, c) && (!get(r+1, c) || !get(r-1, c) || !get(r, c+1) || !get(r, c-1))) g.fillRect(c, ny - 1 - r, 1.2, 1.2);
  }
}
// ---- upload

// ---- upload (direct upload to Supabase Storage)
for (const [id, kind] of [
  ["f-t2w", "t2w"],
  ["f-mask", "mask"],
  ["f-perf", "perf"]
]) {
  $(id).addEventListener("change", async (e) => {
    const f = e.target.files[0];
    if (!f) return;

    say("m-up", `Preparing ${f.name}…`);

    try {
      // 1. Ask backend for a signed Supabase upload URL
      const upload = await api("/api/upload-url", {
        kind: kind,
        name: f.name
      });

      if (!upload.url || !upload.path) {
        throw new Error("Invalid upload URL response from server.");
      }

      // 2. Upload file directly to Supabase (bypasses Vercel body limit)
      say("m-up", `Uploading ${f.name} to storage…`);

      const sent = await fetch(upload.url, {
        method: "PUT",
        headers: {
          "Content-Type": "application/octet-stream"
        },
        body: f
      });

      if (!sent.ok) {
        const message = await sent.text();
        throw new Error(
          `Supabase upload failed (${sent.status}): ${message}`
        );
      }

      // 3. Ask backend to download and process the uploaded NIfTI
      say("m-up", "Processing NIfTI volume…");

      const j = await api("/api/vol-storage", {
        kind: kind,
        path: upload.path,
        name: f.name,
        session: st.sess
      });

      // 4. Update application state
      st.sess = j.session;
      st.has = j.has;

      if (kind === "t2w") {
        st.sec = null;
        st.sag = null;
        st.res = null;
      }

      $("t-" + kind).classList.add("ok");
      $("st1").classList.add("done");

      say(
        "m-up",
        `${kind}: ${j.shape.join("×")} voxels, ` +
        `${j.voxel_mm.join(" × ")} mm. Loaded: ${j.has.join(", ")}.`
      );

      buildSrc();

      if (kind !== "perf" && st.has.includes("t2w")) {
        await loadSag();
      }

    } catch (err) {
      console.error("MRI upload error:", err);
      say("m-up", err.message || "Upload failed.", true);
    }
  });
}

// ---- sagittal
async function loadSag() {
  try {
    const j = await api("/api/sagittal", { session: st.sess }); st.sag = { ...j, img: f32(j.img) }; st.line = j.line; st.len = j.length; st.pts = [];
    $("in-pos").max = st.len || 100; $("in-pos").value = Math.round((st.len || 100) / 2); drawSag();
    say("m-sag", j.has_mask ? "Centerline computed from your mask. Choose a position, then extract." : "Click at least 2 points along the centre of the cord (bottom to top) to define the centerline.");
    if (st.len) extract();
  } catch (e) { say("m-sag", e.message, true); }
}
function drawSag() {
  const s = st.sag, cv = $("cv-sag"), [ny, nx] = s.shape; cv.width = nx; cv.height = ny;
  const sorted = Float32Array.from(s.img).sort(), lo = sorted[Math.floor(sorted.length * .01)], hi = sorted[Math.floor(sorted.length * .995)];
  const g = cv.getContext("2d"), im = g.createImageData(nx, ny);
  for (let i = 0; i < s.img.length; i++) { const v = 255 * Math.min(1, Math.max(0, (s.img[i] - lo) / (hi - lo + 1e-9))); im.data.set([v, v, v, 255], i * 4); }
  g.putImageData(im, 0, 0);
  const px = (y, z) => [(y - s.y0) / s.step, (s.ztop - z) / s.step];
  if (st.line) { g.strokeStyle = "#2cc"; g.lineWidth = 1.5; g.beginPath(); st.line.forEach(([y, z], i) => { const [a, b] = px(y, z); i ? g.lineTo(a, b) : g.moveTo(a, b); }); g.stroke();
    const k = Math.min(st.line.length - 1, Math.round(+$("in-pos").value)); const [a, b] = px(...st.line[k]); g.fillStyle = "#f33"; g.beginPath(); g.arc(a, b, 4, 0, 7); g.fill(); }
  g.fillStyle = "#fc0"; st.pts.forEach(([y, z]) => { const [a, b] = px(y, z); g.beginPath(); g.arc(a, b, 3, 0, 7); g.fill(); });
}
$("cv-sag").addEventListener("click", async (e) => {
  if (!st.sag || st.sag.has_mask) return; const r = e.target.getBoundingClientRect(), s = st.sag;
  const col = (e.clientX - r.left) / r.width * s.shape[1], row = (e.clientY - r.top) / r.height * s.shape[0];
  st.pts.push([s.y0 + col * s.step, s.ztop - row * s.step]);
  if (st.pts.length >= 2) { try { const j = await api("/api/centerline", { session: st.sess, points: st.pts }); st.line = j.line; st.len = j.length; $("in-pos").max = j.length; $("in-pos").value = Math.round(j.length / 2); say("m-sag", `Centerline ${j.length} mm long. Choose a position and extract.`); } catch (er) { say("m-sag", er.message, true); } }
  drawSag();
});
$("in-pos").addEventListener("input", () => { $("o-pos").textContent = ` ${$("in-pos").value} mm`; if (st.sag) drawSag(); });
$("in-pos").addEventListener("change", () => { if (st.len) extract(); });
$("b-ext").addEventListener("click", () => extract());
async function extract() {
  say("m-ax", "Extracting…");
  try {
    const j = await api("/api/extract", { session: st.sess, pos: +$("in-pos").value, h: +$("in-h").value, tol: +$("in-tol").value });
    st.sec = { ...j, mask: f32(j.mask), t2: f32(j.t2) }; $("st2").classList.add("done"); const [ny, nx] = j.shape, t = [...st.sec.t2].sort((a, b) => a - b), lo = t[Math.floor(t.length * .01)], hi = t[Math.floor(t.length * .99)];
    paint($("cv-ax"), st.sec.t2, ny, nx, (v) => { const k = 255 * Math.min(1, Math.max(0, (v - lo) / (hi - lo + 1e-9))); return [k, k, k]; });
    outline($("cv-ax"), st.sec.mask, ny, nx, "#f33");
    say("m-ax", `Area ${j.area_mm2.toFixed(1)} mm², plane tilt ${j.tilt_deg.toFixed(0)}° from the scanner z-axis. ${j.method}. Check the red outline before trusting results.`);
    st.strokes = []; st.groups = []; solve();
  } catch (e) { say("m-ax", e.message, true); }
}
// ---- perfusion source
function buildSrc() {
  const items = [["paint", "Paint deficit"], ["preset:A", "A · Uniform"], ["preset:B", "B · Gradient"], ["preset", "C · Focal"], ["preset:D", "D · Bilateral −28%"], ["preset:E", "E · Bilateral −60%"]];
  if (st.has.includes("perf")) items.push(["map", "Uploaded perfusion map"]);
  $("src").innerHTML = ""; items.forEach(([k, t]) => { const b = document.createElement("button"); b.className = "btn" + ((k === st.source || (k.startsWith("preset") && st.source === "preset" && (k === "preset" ? st.preset === "C" : k.split(":")[1] === st.preset))) ? " on" : ""); b.type = "button"; b.textContent = t;
    b.onclick = () => { if (k === "map") { st.source = "map"; } else if (k === "paint") { st.source = "paint"; } else { st.source = "preset"; st.preset = k.split(":")[1] || "C"; } st.strokes = []; st.groups = []; buildSrc(); solve(); }; $("src").append(b); });
}
// ---- painting
let drawing = false;
const brush = () => +$("in-brush").value, depth = () => +$("in-depth").value / 100;
function mm(e) { const r = $("cv-q").getBoundingClientRect(), s = st.sec, [ny, nx] = s.shape; const c = (e.clientX - r.left) / r.width * nx, rr = ny - 1 - (e.clientY - r.top) / r.height * ny; return { x: s.u0 + c * s.h, y: s.v0 + rr * s.h }; }
$("cv-q").addEventListener("pointerdown", (e) => { if (!st.sec || st.source === "map") return; drawing = true; st.groups = st.groups || []; st.groups.push(0); $("cv-q").setPointerCapture(e.pointerId); add(e); });
$("cv-q").addEventListener("pointermove", (e) => { if (drawing) add(e); });
$("cv-q").addEventListener("pointerup", () => { if (drawing) { drawing = false; solve(); } });
function add(e) { const p = mm(e), l = st.strokes[st.strokes.length - 1]; if (l && Math.hypot(l.x - p.x, l.y - p.y) < brush() * .5) return; st.strokes.push({ ...p, r: brush(), depth: depth() }); st.groups[st.groups.length - 1]++; drawQ(); }
$("b-undo").onclick = () => { const n = (st.groups || []).pop(); if (n) { st.strokes.splice(-n, n); solve(); } };
$("b-clear").onclick = () => { st.strokes = []; st.groups = []; solve(); };
// ---- solve + render
let timer; const solve = () => { clearTimeout(timer); timer = setTimeout(run, 120); };
for (const id of ["in-mean", "in-pc", "in-unc"]) $(id).addEventListener("input", () => { $("o-mean").textContent = ` ${$("in-mean").value}% of baseline`; solve(); });
async function run() {
  if (!st.sec) return; if (st.busy) return solve(); st.busy = true; document.body.classList.add("busy");
  try {
    const j = await api("/api/solve_custom", { session: st.sess, source: st.source, preset: st.preset, strokes: st.strokes, mean_scale: +$("in-mean").value / 100, pcrit: +$("in-pc").value, uncertainty: $("in-unc").value ? +$("in-unc").value : null });
    st.res = { ...j, p: f32(j.p), q: f32(j.q) }; render();
  } catch (e) { say("m-rng", e.message, true); } finally { st.busy = false; document.body.classList.remove("busy"); }
}
function drawQ() {
  const r = st.res, [ny, nx] = st.sec.shape; if (!r) return;
  paint($("cv-q"), r.q, ny, nx, (v) => viridis((v - 0) / 1.4), st.sec.mask); const g = $("cv-q").getContext("2d");
  g.strokeStyle = "rgba(255,255,255,.8)"; g.lineWidth = 1; st.strokes.forEach((s) => { g.beginPath(); g.arc((s.x - st.sec.u0) / st.sec.h, ny - 1 - (s.y - st.sec.v0) / st.sec.h, s.r / st.sec.h, 0, 7); g.stroke(); });
}
function render() {
  const r = st.res, [ny, nx] = st.sec.shape, pc = +$("in-pc").value; drawQ();
  paint($("cv-p"), r.p, ny, nx, (v) => heat(v / 30), st.sec.mask); outline($("cv-p"), st.sec.mask, ny, nx, "#4ff", pc, r.p);
  $("r-mean").textContent = r.pmean.toFixed(1) + " mmHg"; $("r-ht").textContent = `Tissue below ${pc} mmHg`; $("r-h").textContent = r.H_pcrit.toFixed(1) + "%"; $("r-min").textContent = r.pmin.toFixed(1) + " mmHg";
  const lo = r.range.low, hi = r.range.high, cl = (h) => Math.min(100, Math.max(0, h));
  $("rng").innerHTML = `<div class="mk" style="left:${cl(lo.H)}%"><span>low ${lo.H.toFixed(1)}%</span></div><div class="mk" style="left:${cl(hi.H)}%"><span>high ${hi.H.toFixed(1)}%</span></div><div class="mk now" style="left:${cl(r.H_pcrit)}%"><span>now ${r.H_pcrit.toFixed(1)}%</span></div>`;
  const bd = $("r-badge"); bd.hidden = false; const hh = r.H_pcrit;
  bd.className = "badge " + (hh < 0.5 ? "b-ok" : hh < 5 ? "b-warn" : "b-bad"); bd.textContent = hh < 0.5 ? "No hypoxic tissue" : hh < 5 ? "Focal hypoxia" : "Substantial hypoxia";
  ["st1", "st2", "st3", "st4"].forEach((id) => $(id).classList.add("done"));
  $("m-rng").textContent = `With these demand-side limits (Vmax ${(r.box.Vmax[0]*1e4).toFixed(2)}–${(r.box.Vmax[1]*1e4).toFixed(2)}×10⁻⁴ s⁻¹, capillary PO₂ ${r.box.pa[0].toFixed(0)}–${r.box.pa[1].toFixed(0)} mmHg, Km ${r.box.Km[0].toFixed(2)}–${r.box.Km[1].toFixed(2)} mmHg) the margin ratio ρ spans ${lo.rho.toFixed(2)} to ${hi.rho.toFixed(2)}, so this same perfusion pattern gives between ${lo.H.toFixed(1)}% and ${hi.H.toFixed(1)}% hypoxic tissue (full PDE). At baseline: ρ = ${r.rho.toFixed(2)}, ${r.H_pcrit.toFixed(1)}% (CDF estimate ${r.Fq_rho.toFixed(1)}%). Blue marker = current setting. Perfusion imaging alone cannot narrow this range.`;
}
function legend(id, fn, mx) { const c = $(id), g = c.getContext("2d"), im = g.createImageData(256, 1); for (let i = 0; i < 256; i++) im.data.set([...fn(i / 255 * mx), 255], i * 4); g.putImageData(im, 0, 0); }
legend("lg-q", (v) => viridis(v / 1.4), 1.4); legend("lg-p", (v) => heat(v / 30), 30);
buildSrc(); $("o-mean").textContent = " 100% of baseline"; $("o-pos").textContent = " 50 mm";

function save(name, blob) { const a = document.createElement("a"); a.href = URL.createObjectURL(blob); a.download = name; a.click(); setTimeout(() => URL.revokeObjectURL(a.href), 1000); }
$("b-csv").onclick = () => { if (!st.res) return; const s = st.sec, [ny, nx] = s.shape; const rows = ["u_mm,v_mm,q,po2_mmHg"];
  for (let r = 0; r < ny; r++) for (let c = 0; c < nx; c++) if (s.mask[r * nx + c] > 0.5) rows.push([(s.u0 + c * s.h).toFixed(3), (s.v0 + r * s.h).toFixed(3), st.res.q[r * nx + c].toFixed(4), st.res.p[r * nx + c].toFixed(3)].join(","));
  save("cord_oxygen.csv", new Blob([rows.join("\n")], { type: "text/csv" })); };
$("b-png").onclick = () => $("cv-p").toBlob((b) => save("cord_po2.png", b));
