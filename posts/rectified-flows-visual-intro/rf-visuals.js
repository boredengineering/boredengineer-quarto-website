/**
 * Tarfy Visual Explainer — Interactive Rectified Flow Matching Engine
 * Zero-dependency Vanilla ES Module + HTML5 Canvas (60 FPS HiDPI)
 *
 * Compatible with:
 *   - Quarto HTML standalone rendering
 *   - AHA Stack (Astro + HTMX + Alpine.js) via idempotent init/destroy hooks
 */

const DATA_CACHE = new Map();
const ACTIVE_INSTANCES = new WeakMap();
const ALL_INSTANCES = new Set();

/* ==========================================================================
   1. Neural ODE Forward Engine (Exact JS port of Python 3-layer SiLU MLP)
   ========================================================================== */

function silu(z) {
  const c = z < -20 ? -20 : z > 20 ? 20 : z;
  return z / (1 + Math.exp(-c));
}

function evalVelocity(model, x, y, t) {
  const s1 = Math.sin(Math.PI * t);
  const c1 = Math.cos(Math.PI * t);
  const s2 = Math.sin(2 * Math.PI * t);
  const c2 = Math.cos(2 * Math.PI * t);

  let h = [x, y, t, s1, c1, s2, c2];
  const W = model.weights;
  const B = model.biases;
  const numLayers = W.length;

  for (let l = 0; l < numLayers; l++) {
    const w = W[l];
    const b = B[l];
    const inDim = h.length;
    const outDim = b.length;
    const next = new Array(outDim);
    const isLast = l === numLayers - 1;
    for (let j = 0; j < outDim; j++) {
      let sum = b[j];
      for (let i = 0; i < inDim; i++) {
        sum += h[i] * w[i][j];
      }
      next[j] = isLast ? sum : silu(sum);
    }
    h = next;
  }
  return h;
}

function integrateEuler(model, x0, y0, nSteps = 32) {
  const pts = [[x0, y0]];
  let x = x0;
  let y = y0;
  const dt = 1 / nSteps;
  for (let k = 0; k < nSteps; k++) {
    const [vx, vy] = evalVelocity(model, x, y, k * dt);
    x += dt * vx;
    y += dt * vy;
    pts.push([x, y]);
  }
  return pts;
}

function integrateEndpoint(model, x0, y0, nSteps = 32) {
  let x = x0;
  let y = y0;
  const dt = 1 / nSteps;
  for (let k = 0; k < nSteps; k++) {
    const [vx, vy] = evalVelocity(model, x, y, k * dt);
    x += dt * vx;
    y += dt * vy;
  }
  return [x, y];
}

function sampleTrajectoryAt(pts, t) {
  const n = pts.length - 1;
  const clamped = Math.max(0, Math.min(1, t));
  const f = clamped * n;
  const i0 = Math.floor(f);
  const i1 = Math.min(n, i0 + 1);
  const a = f - i0;
  return [
    pts[i0][0] * (1 - a) + pts[i1][0] * a,
    pts[i0][1] * (1 - a) + pts[i1][1] * a,
  ];
}

function trajectoryStraightness(pts) {
  let arc = 0;
  for (let i = 1; i < pts.length; i++) {
    arc += Math.hypot(pts[i][0] - pts[i - 1][0], pts[i][1] - pts[i - 1][1]);
  }
  const chord = Math.hypot(
    pts[pts.length - 1][0] - pts[0][0],
    pts[pts.length - 1][1] - pts[0][1]
  );
  return chord > 1e-5 ? arc / chord : 1.0;
}

/* ==========================================================================
   2. Canvas & Theme Helpers
   ========================================================================== */

function getThemeColors(el) {
  const cs = getComputedStyle(el);
  const get = (v, fb) => cs.getPropertyValue(v).trim() || fb;
  return {
    bg: get("--rf-bg", "#ffffff"),
    surface: get("--rf-surface", "#f8fafc"),
    border: get("--rf-border", "#e2e8f0"),
    text: get("--rf-text", "#0f172a"),
    muted: get("--rf-text-muted", "#475569"),
    source: get("--rf-source", "#6366f1"),
    target: get("--rf-target", "#2563eb"),
    fm: get("--rf-fm", "#ea580c"),
    rf: get("--rf-rf", "#059669"),
    error: get("--rf-error", "#dc2626"),
    ot: get("--rf-ot", "#7c3aed"),
  };
}

function setupHiDPI(canvas, logicalW, logicalH) {
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  canvas.width = Math.round(logicalW * dpr);
  canvas.height = Math.round(logicalH * dpr);
  canvas.style.aspectRatio = `${logicalW} / ${logicalH}`;
  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  return ctx;
}

function drawArrow(ctx, x1, y1, x2, y2, color, lineWidth = 2, headLen = 8, dashed = false) {
  const dx = x2 - x1;
  const dy = y2 - y1;
  const len = Math.hypot(dx, dy);
  if (len < 1.5) return;
  const angle = Math.atan2(dy, dx);
  const hl = Math.min(headLen, len * 0.45);

  ctx.save();
  ctx.strokeStyle = color;
  ctx.fillStyle = color;
  ctx.lineWidth = lineWidth;
  ctx.lineCap = "round";
  if (dashed) ctx.setLineDash([5, 4]);

  ctx.beginPath();
  ctx.moveTo(x1, y1);
  ctx.lineTo(x2 - Math.cos(angle) * hl * 0.65, y2 - Math.sin(angle) * hl * 0.65);
  ctx.stroke();

  ctx.setLineDash([]);
  ctx.beginPath();
  ctx.moveTo(x2, y2);
  ctx.lineTo(x2 - hl * Math.cos(angle - Math.PI / 6), y2 - hl * Math.sin(angle - Math.PI / 6));
  ctx.lineTo(x2 - hl * Math.cos(angle + Math.PI / 6), y2 - hl * Math.sin(angle + Math.PI / 6));
  ctx.closePath();
  ctx.fill();
  ctx.restore();
}

function drawDots(ctx, pts, mapFn, color, radius = 2.4, alpha = 0.55) {
  ctx.save();
  ctx.fillStyle = color;
  ctx.globalAlpha = alpha;
  for (let i = 0; i < pts.length; i++) {
    const [sx, sy] = mapFn(pts[i][0], pts[i][1]);
    ctx.beginPath();
    ctx.arc(sx, sy, radius, 0, Math.PI * 2);
    ctx.fill();
  }
  ctx.restore();
}

function drawSubtleGrid(ctx, x0, y0, w, h, step = 36, color = "rgba(148,163,184,0.14)") {
  ctx.save();
  ctx.strokeStyle = color;
  ctx.lineWidth = 1;
  ctx.beginPath();
  for (let x = x0 + step; x < x0 + w; x += step) {
    ctx.moveTo(x, y0);
    ctx.lineTo(x, y0 + h);
  }
  for (let y = y0 + step; y < y0 + h; y += step) {
    ctx.moveTo(x0, y);
    ctx.lineTo(x0 + w, y);
  }
  ctx.stroke();
  ctx.restore();
}

function drawPanelLabel(ctx, text, x, y, color, align = "left") {
  ctx.save();
  ctx.font = '600 13px "Inter", system-ui, sans-serif';
  ctx.fillStyle = color;
  ctx.textAlign = align;
  ctx.fillText(text, x, y);
  ctx.restore();
}

function drawSmallTag(ctx, text, x, y, color, align = "center") {
  ctx.save();
  ctx.font = '600 11.5px "JetBrains Mono", monospace';
  ctx.fillStyle = color;
  ctx.textAlign = align;
  ctx.fillText(text, x, y);
  ctx.restore();
}

function canvasPointerPos(canvas, evt, logicalW, logicalH) {
  const rect = canvas.getBoundingClientRect();
  const clientX = evt.touches ? evt.touches[0].clientX : evt.clientX;
  const clientY = evt.touches ? evt.touches[0].clientY : evt.clientY;
  return [
    ((clientX - rect.left) / rect.width) * logicalW,
    ((clientY - rect.top) / rect.height) * logicalH,
  ];
}

function randNormal(std = 0.58) {
  let u = 0;
  let v = 0;
  while (u === 0) u = Math.random();
  while (v === 0) v = Math.random();
  return Math.sqrt(-2.0 * Math.log(u)) * Math.cos(2.0 * Math.PI * v) * std;
}

/* ==========================================================================
   3. Widget Shell Builder & Animation Loop Manager
   ========================================================================== */

function createWidgetShell(container, { legend = [], badges = [], controlsHtml = "", height = 340, width = 820, staticCursor = false }) {
  container.innerHTML = "";
  const card = document.createElement("div");
  card.className = "rf-card";

  const header = document.createElement("div");
  header.className = "rf-header";

  const leg = document.createElement("div");
  leg.className = "rf-legend";
  for (const item of legend) {
    const span = document.createElement("span");
    span.className = "rf-legend-item";
    const sw = document.createElement("span");
    sw.className = item.type === "line" ? "rf-line-swatch" : "rf-dot";
    sw.style.background = item.color;
    span.appendChild(sw);
    span.appendChild(document.createTextNode(item.label));
    leg.appendChild(span);
  }
  header.appendChild(leg);

  const badgeWrap = document.createElement("div");
  badgeWrap.className = "rf-badges";
  const badgeRefs = {};
  for (const b of badges) {
    const pill = document.createElement("span");
    pill.className = `rf-pill ${b.cls || ""}`;
    pill.textContent = b.text;
    badgeWrap.appendChild(pill);
    if (b.id) badgeRefs[b.id] = pill;
  }
  header.appendChild(badgeWrap);
  card.appendChild(header);

  const stage = document.createElement("div");
  stage.className = "rf-stage";
  const canvas = document.createElement("canvas");
  canvas.className = staticCursor ? "rf-canvas rf-canvas-static" : "rf-canvas";
  stage.appendChild(canvas);
  card.appendChild(stage);

  let controls = null;
  if (controlsHtml) {
    controls = document.createElement("div");
    controls.className = "rf-controls";
    controls.innerHTML = controlsHtml;
    card.appendChild(controls);
  }

  container.appendChild(card);
  const ctx = setupHiDPI(canvas, width, height);
  return { card, canvas, ctx, controls, badgeRefs, width, height };
}

function createLoopController(container, onTick) {
  let rafId = null;
  const checkInView = () => {
    if (typeof window === "undefined") return true;
    const rect = container.getBoundingClientRect();
    const vh = window.innerHeight || 900;
    return rect.width > 0 && rect.height > 0 && rect.top < vh + 200 && rect.bottom > -200;
  };
  let visible = typeof IntersectionObserver === "undefined" ? true : checkInView();
  let playing = true;
  let lastTs = null;
  let destroyed = false;

  const schedule = () => {
    if (!destroyed && visible && playing && rafId === null) {
      rafId = requestAnimationFrame(step);
    }
  };

  const stopRaf = () => {
    if (rafId !== null) {
      cancelAnimationFrame(rafId);
      rafId = null;
    }
    lastTs = null;
  };

  const step = (ts) => {
    rafId = null;
    if (destroyed || !visible || !playing) return;
    if (lastTs === null) lastTs = ts;
    const dt = Math.min((ts - lastTs) / 1000, 0.05);
    lastTs = ts;
    onTick(dt);
    schedule();
  };

  let io = null;
  if (typeof IntersectionObserver !== "undefined") {
    io = new IntersectionObserver(
      (entries) => {
        visible = entries.some((e) => e.isIntersecting);
        if (visible) schedule();
        else stopRaf();
      },
      { threshold: 0.01, rootMargin: "150px 0px" }
    );
    io.observe(container);
  }
  if (visible) schedule();

  return {
    setPlaying(p) {
      playing = p;
      if (playing) {
        visible = true;
        schedule();
      } else {
        stopRaf();
      }
    },
    wake() {
      visible = true;
      schedule();
    },
    isPlaying: () => playing,
    destroy() {
      destroyed = true;
      stopRaf();
      if (io) io.disconnect();
    },
  };
}

/* ==========================================================================
   4. All 18 Interactive Figure Renderers
   ========================================================================== */

// Shared left-to-right transport mapper for a panel region
function makeTransportMapper(xLeft, xRight, yMid, scale) {
  return (x, y, t) => [
    xLeft + (xRight - xLeft) * t + x * scale,
    yMid - y * scale,
  ];
}

// Shared 2D centered mapper for a square panel region
function makeCenteredMapper(cx, cy, scale) {
  return (x, y) => [cx + x * scale, cy - y * scale];
}

// ---------- FIGURE 1: Hero Side-by-Side (FM vs RF Left-to-Right Transport) ----------
function mountHeroComparison(container, data) {
  const C = getThemeColors(container);
  const { fm, rf } = data.models;
  const W = 860, H = 350;

  const { canvas, ctx, controls, badgeRefs } = createWidgetShell(container, {
    width: W, height: H,
    legend: [
      { label: "Source p₀", color: C.source },
      { label: "Target p₁", color: C.target },
      { label: "Flow Matching (curved)", color: C.fm, type: "line" },
      { label: "Rectified Flow (straight)", color: C.rf, type: "line" },
    ],
    badges: [
      { id: "time", text: "t = 0.00" },
      { text: `FM ratio ${data.meta.metrics.fm.straightness_ratio.toFixed(2)}×`, cls: "rf-pill-fm" },
      { text: `RF ratio ${data.meta.metrics.rf.straightness_ratio.toFixed(2)}×`, cls: "rf-pill-rf" },
    ],
    controlsHtml: `
      <button class="rf-btn" data-action="play">Pause</button>
      <div class="rf-slider-wrap">
        <span class="rf-slider-label" data-role="tlabel">t = 0.00</span>
        <input class="rf-slider" type="range" min="0" max="1" step="0.005" value="0" data-role="slider" />
      </div>
      <button class="rf-btn" data-action="resample">New Samples</button>
      <span class="rf-hint">Click either panel to spawn matched trajectories</span>
    `,
  });

  // Precompute cloud trajectories (160 particles) + highlight paths
  const cloudSrc = data.vis.source.slice(0, 150);
  const cloudFM = cloudSrc.map(([x, y]) => integrateEuler(fm, x, y, 28));
  const cloudRF = cloudSrc.map(([x, y]) => integrateEuler(rf, x, y, 28));

  let highlights = data.vis.highlight_x0.slice(0, 8).map(([x, y]) => ({
    fm: integrateEuler(fm, x, y, 36),
    rf: integrateEuler(rf, x, y, 36),
  }));

  let t = 0.72;
  let pauseHold = 0;
  const slider = controls.querySelector('[data-role="slider"]');
  const tlabel = controls.querySelector('[data-role="tlabel"]');
  const playBtn = controls.querySelector('[data-action="play"]');

  const mapL = makeTransportMapper(82, 342, 185, 42);
  const mapR = makeTransportMapper(514, 774, 185, 42);

  function drawPanel(panelX, panelW, title, accent, mapFn, cloudTrajs, hlKey) {
    drawSubtleGrid(ctx, panelX, 0, panelW, H, 32);
    drawPanelLabel(ctx, title, panelX + 16, 26, accent);

    // Source & target clouds
    drawDots(ctx, data.vis.source.slice(0, 140), (x, y) => mapFn(x, y, 0), C.source, 2.0, 0.25);
    drawDots(ctx, data.vis.target.slice(0, 220), (x, y) => mapFn(x, y, 1), C.target, 2.0, 0.25);

    drawSmallTag(ctx, "p₀ (t=0)", mapFn(0, -1.55, 0)[0], H - 14, C.source);
    drawSmallTag(ctx, "p₁ (t=1)", mapFn(0, -1.55, 1)[0], H - 14, C.target);

    // Moving particles
    ctx.save();
    ctx.fillStyle = accent;
    ctx.globalAlpha = 0.55;
    for (let i = 0; i < cloudTrajs.length; i++) {
      const [px, py] = sampleTrajectoryAt(cloudTrajs[i], t);
      const [sx, sy] = mapFn(px, py, t);
      ctx.beginPath();
      ctx.arc(sx, sy, 2.2, 0, Math.PI * 2);
      ctx.fill();
    }
    ctx.restore();

    // Highlighted trajectories up to t
    for (let h = 0; h < highlights.length; h++) {
      const pts = highlights[h][hlKey];
      const maxIdx = Math.floor(t * (pts.length - 1));
      ctx.save();
      ctx.strokeStyle = accent;
      ctx.lineWidth = 2.0;
      ctx.globalAlpha = 0.88;
      ctx.beginPath();
      for (let k = 0; k <= maxIdx; k++) {
        const tk = k / (pts.length - 1);
        const [sx, sy] = mapFn(pts[k][0], pts[k][1], tk);
        if (k === 0) ctx.moveTo(sx, sy);
        else ctx.lineTo(sx, sy);
      }
      const [curX, curY] = sampleTrajectoryAt(pts, t);
      const [csx, csy] = mapFn(curX, curY, t);
      ctx.lineTo(csx, csy);
      ctx.stroke();

      ctx.fillStyle = accent;
      ctx.beginPath();
      ctx.arc(csx, csy, 3.8, 0, Math.PI * 2);
      ctx.fill();
      ctx.strokeStyle = C.bg;
      ctx.lineWidth = 1.4;
      ctx.stroke();
      ctx.restore();
    }
  }

  function render() {
    ctx.clearRect(0, 0, W, H);
    ctx.fillStyle = C.bg;
    ctx.fillRect(0, 0, W, H);

    drawPanel(0, W / 2, "Standard Flow Matching (1-FM)", C.fm, mapL, cloudFM, "fm");
    drawPanel(W / 2, W / 2, "Rectified Flow (Reflow)", C.rf, mapR, cloudRF, "rf");

    // Center divider
    ctx.save();
    ctx.strokeStyle = C.border;
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.moveTo(W / 2, 0);
    ctx.lineTo(W / 2, H);
    ctx.stroke();
    ctx.restore();

    slider.value = t.toFixed(3);
    tlabel.textContent = `t = ${t.toFixed(2)}`;
    badgeRefs.time.textContent = `t = ${t.toFixed(2)}`;
  }

  const loop = createLoopController(container, (dt) => {
    if (pauseHold > 0) {
      pauseHold -= dt;
      if (pauseHold <= 0) t = 0;
    } else {
      t += dt * 0.28;
      if (t >= 1) {
        t = 1;
        pauseHold = 1.1;
      }
    }
    render();
  });

  playBtn.addEventListener("click", () => {
    const next = !loop.isPlaying();
    loop.setPlaying(next);
    playBtn.textContent = next ? "Pause" : "Play";
  });

  slider.addEventListener("input", () => {
    loop.setPlaying(false);
    playBtn.textContent = "Play";
    t = parseFloat(slider.value);
    pauseHold = 0;
    render();
  });

  controls.querySelector('[data-action="resample"]').addEventListener("click", () => {
    highlights = Array.from({ length: 8 }, () => {
      const x0 = randNormal(0.62);
      const y0 = randNormal(0.62);
      return { fm: integrateEuler(fm, x0, y0, 36), rf: integrateEuler(rf, x0, y0, 36) };
    });
    t = 0;
    pauseHold = 0;
    render();
  });

  canvas.addEventListener("click", (e) => {
    const [mx, my] = canvasPointerPos(canvas, e, W, H);
    const isRight = mx > W / 2;
    const xBase = isRight ? 514 : 82;
    const x0 = Math.max(-1.4, Math.min(1.4, (mx - xBase) / 42));
    const y0 = Math.max(-1.4, Math.min(1.4, (185 - my) / 42));
    highlights.push({ fm: integrateEuler(fm, x0, y0, 36), rf: integrateEuler(rf, x0, y0, 36) });
    if (highlights.length > 12) highlights.shift();
    t = 0.01;
    pauseHold = 0;
    render();
  });

  render();
  return () => loop.destroy();
}

// ---------- FIGURE 2: Curved Flow Matching Transport ----------
function mountFmCurvedFlow(container, data) {
  const C = getThemeColors(container);
  const { fm } = data.models;
  const W = 820, H = 320;

  const { canvas, ctx, controls, badgeRefs } = createWidgetShell(container, {
    width: W, height: H,
    legend: [
      { label: "Source Noise p₀", color: C.source },
      { label: "Target Manifold p₁", color: C.target },
      { label: "Curved FM Trajectories", color: C.fm, type: "line" },
    ],
    badges: [{ id: "time", text: "t = 0.00" }],
    controlsHtml: `
      <button class="rf-btn" data-action="play">Pause</button>
      <div class="rf-slider-wrap">
        <span class="rf-slider-label" data-role="tlabel">t = 0.00</span>
        <input class="rf-slider" type="range" min="0" max="1" step="0.005" value="0" data-role="slider" />
      </div>
      <span class="rf-hint">Tap anywhere near p₀ (left) to launch a custom trajectory</span>
    `,
  });

  const mapFn = makeTransportMapper(150, 670, 165, 58);
  const cloudTrajs = data.vis.source.slice(0, 220).map(([x, y]) => integrateEuler(fm, x, y, 30));
  let hl = data.vis.highlight_x0.slice(0, 10).map(([x, y]) => integrateEuler(fm, x, y, 36));
  let t = 0.70;
  let hold = 0;

  const slider = controls.querySelector('[data-role="slider"]');
  const tlabel = controls.querySelector('[data-role="tlabel"]');
  const playBtn = controls.querySelector('[data-action="play"]');

  function render() {
    ctx.clearRect(0, 0, W, H);
    ctx.fillStyle = C.bg;
    ctx.fillRect(0, 0, W, H);
    drawSubtleGrid(ctx, 0, 0, W, H, 36);

    drawDots(ctx, data.vis.source.slice(0, 180), (x, y) => mapFn(x, y, 0), C.source, 2.3, 0.25);
    drawDots(ctx, data.vis.target.slice(0, 260), (x, y) => mapFn(x, y, 1), C.target, 2.3, 0.25);
    drawSmallTag(ctx, "Source p₀ (t = 0)", 150, H - 14, C.source);
    drawSmallTag(ctx, "Target p₁ (t = 1)", 670, H - 14, C.target);

    // Moving swarm
    ctx.save();
    ctx.fillStyle = C.fm;
    ctx.globalAlpha = 0.48;
    for (let i = 0; i < cloudTrajs.length; i++) {
      const [px, py] = sampleTrajectoryAt(cloudTrajs[i], t);
      const [sx, sy] = mapFn(px, py, t);
      ctx.beginPath();
      ctx.arc(sx, sy, 2.4, 0, Math.PI * 2);
      ctx.fill();
    }
    ctx.restore();

    // Highlighted trajectories
    for (const pts of hl) {
      const maxI = Math.floor(t * (pts.length - 1));
      ctx.save();
      ctx.strokeStyle = C.fm;
      ctx.lineWidth = 2.1;
      ctx.globalAlpha = 0.85;
      ctx.beginPath();
      for (let k = 0; k <= maxI; k++) {
        const [sx, sy] = mapFn(pts[k][0], pts[k][1], k / (pts.length - 1));
        if (k === 0) ctx.moveTo(sx, sy);
        else ctx.lineTo(sx, sy);
      }
      const [cx, cy] = sampleTrajectoryAt(pts, t);
      const [csx, csy] = mapFn(cx, cy, t);
      ctx.lineTo(csx, csy);
      ctx.stroke();

      ctx.fillStyle = C.fm;
      ctx.beginPath();
      ctx.arc(csx, csy, 4.2, 0, Math.PI * 2);
      ctx.fill();
      ctx.strokeStyle = C.bg;
      ctx.lineWidth = 1.5;
      ctx.stroke();
      ctx.restore();
    }

    slider.value = t.toFixed(3);
    tlabel.textContent = `t = ${t.toFixed(2)}`;
    badgeRefs.time.textContent = `t = ${t.toFixed(2)}`;
  }

  const loop = createLoopController(container, (dt) => {
    if (hold > 0) {
      hold -= dt;
      if (hold <= 0) t = 0;
    } else {
      t += dt * 0.26;
      if (t >= 1) { t = 1; hold = 1.0; }
    }
    render();
  });

  playBtn.addEventListener("click", () => {
    const p = !loop.isPlaying();
    loop.setPlaying(p);
    playBtn.textContent = p ? "Pause" : "Play";
  });
  slider.addEventListener("input", () => {
    loop.setPlaying(false);
    playBtn.textContent = "Play";
    t = parseFloat(slider.value);
    hold = 0;
    render();
  });
  canvas.addEventListener("click", (e) => {
    const [mx, my] = canvasPointerPos(canvas, e, W, H);
    const x0 = Math.max(-1.4, Math.min(1.4, (mx - 150) / 58));
    const y0 = Math.max(-1.4, Math.min(1.4, (165 - my) / 58));
    hl.push(integrateEuler(fm, x0, y0, 36));
    if (hl.length > 14) hl.shift();
    t = 0.01;
    hold = 0;
    render();
  });

  render();
  return () => loop.destroy();
}

// ---------- FIGURE 3: Continuous Normalizing Flow Probability Path p_t(x) ----------
function mountProbabilityPath(container, data) {
  const C = getThemeColors(container);
  const { fm } = data.models;
  const W = 820, H = 310;

  const { ctx, controls, badgeRefs } = createWidgetShell(container, {
    width: W, height: H, staticCursor: true,
    legend: [
      { label: "Density p_t(x)", color: C.target },
      { label: "Sample Trajectories ψ_t(x₀)", color: C.fm, type: "line" },
    ],
    badges: [{ id: "time", text: "p_t at t = 0.00" }],
    controlsHtml: `
      <button class="rf-btn" data-action="play">Pause</button>
      <div class="rf-slider-wrap">
        <span class="rf-slider-label" data-role="tlabel">t = 0.00</span>
        <input class="rf-slider" type="range" min="0" max="1" step="0.005" value="0" data-role="slider" />
      </div>
      <span class="rf-hint">Snapshots show marginal density p_t evolving continuously</span>
    `,
  });

  const mapFn = makeTransportMapper(135, 685, 158, 54);
  const cloudTrajs = data.vis.source.slice(0, 260).map(([x, y]) => integrateEuler(fm, x, y, 28));
  const sampleTrajs = data.vis.highlight_x0.slice(0, 6).map(([x, y]) => integrateEuler(fm, x, y, 36));
  const snapshots = [0, 0.25, 0.5, 0.75, 1.0];
  let t = 0.55;

  const slider = controls.querySelector('[data-role="slider"]');
  const tlabel = controls.querySelector('[data-role="tlabel"]');
  const playBtn = controls.querySelector('[data-action="play"]');

  function render() {
    ctx.clearRect(0, 0, W, H);
    ctx.fillStyle = C.bg;
    ctx.fillRect(0, 0, W, H);
    drawSubtleGrid(ctx, 0, 0, W, H, 36);

    // Faint ghost snapshots at t = 0, 0.25, 0.5, 0.75, 1
    for (const ts of snapshots) {
      ctx.save();
      ctx.fillStyle = C.target;
      ctx.globalAlpha = ts === 0 || ts === 1 ? 0.14 : 0.07;
      for (let i = 0; i < cloudTrajs.length; i += 2) {
        const [px, py] = sampleTrajectoryAt(cloudTrajs[i], ts);
        const [sx, sy] = mapFn(px, py, ts);
        ctx.beginPath();
        ctx.arc(sx, sy, 3.0, 0, Math.PI * 2);
        ctx.fill();
      }
      ctx.restore();
      drawSmallTag(ctx, `t=${ts.toFixed(2)}`, mapFn(0, 0, ts)[0], H - 12, C.muted);
    }

    // Active soft density cloud at current t (radial soft blobs)
    ctx.save();
    for (let i = 0; i < cloudTrajs.length; i++) {
      const [px, py] = sampleTrajectoryAt(cloudTrajs[i], t);
      const [sx, sy] = mapFn(px, py, t);
      ctx.fillStyle = "rgba(37, 99, 235, 0.08)";
      ctx.beginPath();
      ctx.arc(sx, sy, 10, 0, Math.PI * 2);
      ctx.fill();
      ctx.fillStyle = "rgba(37, 99, 235, 0.58)";
      ctx.beginPath();
      ctx.arc(sx, sy, 2.2, 0, Math.PI * 2);
      ctx.fill();
    }
    ctx.restore();

    // Vertical time cursor
    const txLine = mapFn(0, 0, t)[0];
    ctx.save();
    ctx.strokeStyle = "rgba(37, 99, 235, 0.22)";
    ctx.setLineDash([4, 4]);
    ctx.beginPath();
    ctx.moveTo(txLine, 22);
    ctx.lineTo(txLine, H - 28);
    ctx.stroke();
    ctx.restore();

    // Overlaid individual trajectories
    for (const pts of sampleTrajs) {
      ctx.save();
      ctx.strokeStyle = C.fm;
      ctx.lineWidth = 1.9;
      ctx.globalAlpha = 0.78;
      ctx.beginPath();
      for (let k = 0; k < pts.length; k++) {
        const [sx, sy] = mapFn(pts[k][0], pts[k][1], k / (pts.length - 1));
        if (k === 0) ctx.moveTo(sx, sy);
        else ctx.lineTo(sx, sy);
      }
      ctx.stroke();
      const [px, py] = sampleTrajectoryAt(pts, t);
      const [sx, sy] = mapFn(px, py, t);
      ctx.fillStyle = C.fm;
      ctx.beginPath();
      ctx.arc(sx, sy, 4.2, 0, Math.PI * 2);
      ctx.fill();
      ctx.strokeStyle = C.bg;
      ctx.lineWidth = 1.4;
      ctx.stroke();
      ctx.restore();
    }

    slider.value = t.toFixed(3);
    tlabel.textContent = `t = ${t.toFixed(2)}`;
    badgeRefs.time.textContent = `p_t at t = ${t.toFixed(2)}`;
  }

  const loop = createLoopController(container, (dt) => {
    t = (t + dt * 0.22) % 1.001;
    if (t > 1) t = 0;
    render();
  });

  playBtn.addEventListener("click", () => {
    const p = !loop.isPlaying();
    loop.setPlaying(p);
    playBtn.textContent = p ? "Pause" : "Play";
  });
  slider.addEventListener("input", () => {
    loop.setPlaying(false);
    playBtn.textContent = "Play";
    t = parseFloat(slider.value);
    render();
  });

  render();
  return () => loop.destroy();
}

// ---------- FIGURE 4: Single Sample Trajectory ----------
function mountSingleTrajectory(container, data) {
  const C = getThemeColors(container);
  const { fm } = data.models;
  const W = 820, H = 300;

  const { canvas, ctx, controls, badgeRefs } = createWidgetShell(container, {
    width: W, height: H,
    legend: [
      { label: "Source p₀", color: C.source },
      { label: "Target p₁", color: C.target },
      { label: "Trajectory ψ_t(x₀)", color: C.fm, type: "line" },
      { label: "Instantaneous velocity v_θ(x_t, t)", color: C.rf, type: "line" },
    ],
    badges: [{ id: "pos", text: "x_t = (0.00, 0.00)" }],
    controlsHtml: `
      <button class="rf-btn" data-action="play">Pause</button>
      <div class="rf-slider-wrap">
        <span class="rf-slider-label" data-role="tlabel">t = 0.00</span>
        <input class="rf-slider" type="range" min="0" max="1" step="0.005" value="0" data-role="slider" />
      </div>
      <button class="rf-btn" data-action="sample">New Sample</button>
      <span class="rf-hint">Tap anywhere in p₀ to trace a new sample</span>
    `,
  });

  const mapFn = makeTransportMapper(155, 665, 152, 56);
  let curX0 = data.vis.highlight_x0[0];
  let pts = integrateEuler(fm, curX0[0], curX0[1], 48);
  let t = 0.65;
  let hold = 0;

  const slider = controls.querySelector('[data-role="slider"]');
  const tlabel = controls.querySelector('[data-role="tlabel"]');
  const playBtn = controls.querySelector('[data-action="play"]');

  function render() {
    ctx.clearRect(0, 0, W, H);
    ctx.fillStyle = C.bg;
    ctx.fillRect(0, 0, W, H);
    drawSubtleGrid(ctx, 0, 0, W, H, 36);

    drawDots(ctx, data.vis.source.slice(0, 180), (x, y) => mapFn(x, y, 0), C.source, 2.3, 0.3);
    drawDots(ctx, data.vis.target.slice(0, 260), (x, y) => mapFn(x, y, 1), C.target, 2.3, 0.3);
    drawSmallTag(ctx, "x₀ ~ p₀", 155, H - 14, C.source);
    drawSmallTag(ctx, "x₁ ~ p₁", 665, H - 14, C.target);

    // Full ghost curve
    ctx.save();
    ctx.strokeStyle = C.fm;
    ctx.globalAlpha = 0.22;
    ctx.lineWidth = 2.2;
    ctx.setLineDash([5, 5]);
    ctx.beginPath();
    for (let k = 0; k < pts.length; k++) {
      const [sx, sy] = mapFn(pts[k][0], pts[k][1], k / (pts.length - 1));
      if (k === 0) ctx.moveTo(sx, sy);
      else ctx.lineTo(sx, sy);
    }
    ctx.stroke();
    ctx.restore();

    // Traced path up to t
    const maxI = Math.floor(t * (pts.length - 1));
    ctx.save();
    ctx.strokeStyle = C.fm;
    ctx.lineWidth = 3.0;
    ctx.beginPath();
    for (let k = 0; k <= maxI; k++) {
      const [sx, sy] = mapFn(pts[k][0], pts[k][1], k / (pts.length - 1));
      if (k === 0) ctx.moveTo(sx, sy);
      else ctx.lineTo(sx, sy);
    }
    const [px, py] = sampleTrajectoryAt(pts, t);
    const [csx, csy] = mapFn(px, py, t);
    ctx.lineTo(csx, csy);
    ctx.stroke();
    ctx.restore();

    // Instantaneous velocity arrow (in projected space: d/dt [xL + (xR-xL)t + s*x, yMid - s*y])
    const [vx, vy] = evalVelocity(fm, px, py, t);
    const dxScreen = (665 - 155) * 0.14 + vx * 56 * 0.22;
    const dyScreen = -vy * 56 * 0.22;
    drawArrow(ctx, csx, csy, csx + dxScreen, csy + dyScreen, C.rf, 2.6, 9);

    // Start & current point
    const [s0x, s0y] = mapFn(pts[0][0], pts[0][1], 0);
    ctx.fillStyle = C.source;
    ctx.beginPath(); ctx.arc(s0x, s0y, 5, 0, Math.PI * 2); ctx.fill();

    ctx.fillStyle = C.fm;
    ctx.beginPath(); ctx.arc(csx, csy, 6.2, 0, Math.PI * 2); ctx.fill();
    ctx.strokeStyle = C.bg; ctx.lineWidth = 2; ctx.stroke();

    slider.value = t.toFixed(3);
    tlabel.textContent = `t = ${t.toFixed(2)}`;
    badgeRefs.pos.textContent = `x_t = (${px.toFixed(2)}, ${py.toFixed(2)})`;
  }

  const loop = createLoopController(container, (dt) => {
    if (hold > 0) {
      hold -= dt;
      if (hold <= 0) t = 0;
    } else {
      t += dt * 0.28;
      if (t >= 1) { t = 1; hold = 0.9; }
    }
    render();
  });

  playBtn.addEventListener("click", () => {
    const p = !loop.isPlaying();
    loop.setPlaying(p);
    playBtn.textContent = p ? "Pause" : "Play";
  });
  slider.addEventListener("input", () => {
    loop.setPlaying(false);
    playBtn.textContent = "Play";
    t = parseFloat(slider.value);
    hold = 0;
    render();
  });
  controls.querySelector('[data-action="sample"]').addEventListener("click", () => {
    curX0 = [randNormal(0.65), randNormal(0.65)];
    pts = integrateEuler(fm, curX0[0], curX0[1], 48);
    t = 0; hold = 0; render();
  });
  canvas.addEventListener("click", (e) => {
    const [mx, my] = canvasPointerPos(canvas, e, W, H);
    curX0 = [
      Math.max(-1.4, Math.min(1.4, (mx - 155) / 56)),
      Math.max(-1.4, Math.min(1.4, (152 - my) / 56)),
    ];
    pts = integrateEuler(fm, curX0[0], curX0[1], 48);
    t = 0; hold = 0; render();
  });

  render();
  return () => loop.destroy();
}

// ---------- FIGURE 5: Euler Integration Stepping ----------
function mountEulerIntegration(container, data) {
  const C = getThemeColors(container);
  const { fm } = data.models;
  const W = 820, H = 310;

  const { canvas, ctx, controls, badgeRefs } = createWidgetShell(container, {
    width: W, height: H,
    legend: [
      { label: "Exact ODE Trajectory (64 steps)", color: C.muted, type: "line" },
      { label: "Discrete Euler Steps", color: C.fm, type: "line" },
    ],
    badges: [
      { id: "steps", text: "N = 16 steps" },
      { id: "err", text: "err = 0.000", cls: "rf-pill-fm" },
    ],
    controlsHtml: `
      <button class="rf-btn" data-action="play">Pause</button>
      <div class="rf-slider-wrap">
        <span class="rf-slider-label" data-role="nlabel">Steps: 16</span>
        <input class="rf-slider" type="range" min="2" max="24" step="1" value="16" data-role="nslider" />
      </div>
      <button class="rf-btn" data-action="sample">New Sample</button>
      <span class="rf-hint">Lower N to watch Euler drift off the curved ODE path</span>
    `,
  });

  const mapFn = makeTransportMapper(145, 675, 156, 56);
  let curX0 = data.vis.highlight_x0[2];
  let nSteps = 16;
  let exactPts = integrateEuler(fm, curX0[0], curX0[1], 64);
  let eulerPts = integrateEuler(fm, curX0[0], curX0[1], nSteps);
  let animStep = 16;
  let accum = 0;

  const nslider = controls.querySelector('[data-role="nslider"]');
  const nlabel = controls.querySelector('[data-role="nlabel"]');
  const playBtn = controls.querySelector('[data-action="play"]');

  function recompute() {
    exactPts = integrateEuler(fm, curX0[0], curX0[1], 64);
    eulerPts = integrateEuler(fm, curX0[0], curX0[1], nSteps);
    const e1 = exactPts[exactPts.length - 1];
    const e2 = eulerPts[eulerPts.length - 1];
    const err = Math.hypot(e1[0] - e2[0], e1[1] - e2[1]);
    badgeRefs.steps.textContent = `N = ${nSteps} steps`;
    badgeRefs.err.textContent = `endpoint err = ${err.toFixed(3)}`;
    nlabel.textContent = `Steps: ${nSteps}`;
  }

  function render() {
    ctx.clearRect(0, 0, W, H);
    ctx.fillStyle = C.bg;
    ctx.fillRect(0, 0, W, H);
    drawSubtleGrid(ctx, 0, 0, W, H, 36);

    drawDots(ctx, data.vis.source.slice(0, 150), (x, y) => mapFn(x, y, 0), C.source, 2.0, 0.22);
    drawDots(ctx, data.vis.target.slice(0, 220), (x, y) => mapFn(x, y, 1), C.target, 2.0, 0.22);

    // Exact reference trajectory
    ctx.save();
    ctx.strokeStyle = C.muted;
    ctx.lineWidth = 2;
    ctx.setLineDash([5, 4]);
    ctx.beginPath();
    for (let k = 0; k < exactPts.length; k++) {
      const [sx, sy] = mapFn(exactPts[k][0], exactPts[k][1], k / (exactPts.length - 1));
      if (k === 0) ctx.moveTo(sx, sy);
      else ctx.lineTo(sx, sy);
    }
    ctx.stroke();
    ctx.restore();

    // Discrete Euler arrows up to animStep
    const showK = Math.min(nSteps, Math.floor(animStep));
    for (let k = 0; k < showK; k++) {
      const [sx1, sy1] = mapFn(eulerPts[k][0], eulerPts[k][1], k / nSteps);
      const [sx2, sy2] = mapFn(eulerPts[k + 1][0], eulerPts[k + 1][1], (k + 1) / nSteps);
      drawArrow(ctx, sx1, sy1, sx2, sy2, C.fm, 2.3, 8);
      ctx.fillStyle = C.fm;
      ctx.beginPath(); ctx.arc(sx1, sy1, 3.2, 0, Math.PI * 2); ctx.fill();
    }

    // Current Euler node
    const curK = Math.min(nSteps, showK);
    const [cx, cy] = mapFn(eulerPts[curK][0], eulerPts[curK][1], curK / nSteps);
    ctx.fillStyle = C.fm;
    ctx.beginPath(); ctx.arc(cx, cy, 5.2, 0, Math.PI * 2); ctx.fill();
    ctx.strokeStyle = C.bg; ctx.lineWidth = 1.6; ctx.stroke();

    // Show error line when finished
    if (showK >= nSteps) {
      const [ex, ey] = mapFn(exactPts[exactPts.length - 1][0], exactPts[exactPts.length - 1][1], 1);
      ctx.save();
      ctx.strokeStyle = C.error;
      ctx.lineWidth = 2;
      ctx.beginPath(); ctx.moveTo(cx, cy); ctx.lineTo(ex, ey); ctx.stroke();
      ctx.restore();
    }
  }

  recompute();
  const loop = createLoopController(container, (dt) => {
    accum += dt;
    const rate = Math.max(3, nSteps * 0.45);
    animStep += dt * rate;
    if (animStep > nSteps + 4) animStep = 0;
    render();
  });

  playBtn.addEventListener("click", () => {
    const p = !loop.isPlaying();
    loop.setPlaying(p);
    playBtn.textContent = p ? "Pause" : "Play";
  });
  nslider.addEventListener("input", () => {
    nSteps = parseInt(nslider.value, 10);
    recompute();
    animStep = nSteps;
    render();
  });
  controls.querySelector('[data-action="sample"]').addEventListener("click", () => {
    curX0 = [randNormal(0.68), randNormal(0.68)];
    recompute();
    animStep = 0;
    render();
  });
  canvas.addEventListener("click", (e) => {
    const [mx, my] = canvasPointerPos(canvas, e, W, H);
    curX0 = [
      Math.max(-1.4, Math.min(1.4, (mx - 145) / 56)),
      Math.max(-1.4, Math.min(1.4, (156 - my) / 56)),
    ];
    recompute();
    animStep = 0;
    render();
  });

  render();
  return () => loop.destroy();
}

// ---------- FIGURE 6: Linear Interpolation Path ----------
function mountLinearInterpolation(container, data) {
  const C = getThemeColors(container);
  const W = 780, H = 290;

  const { canvas, ctx, controls, badgeRefs } = createWidgetShell(container, {
    width: W, height: H,
    legend: [
      { label: "Source x₀", color: C.source },
      { label: "Target x₁", color: C.target },
      { label: "Interpolant x_t = (1-t)x₀ + t x₁", color: C.rf, type: "line" },
    ],
    badges: [{ id: "eq", text: "x_t = 0.50·x₀ + 0.50·x₁" }],
    controlsHtml: `
      <button class="rf-btn" data-action="play">Pause</button>
      <div class="rf-slider-wrap">
        <span class="rf-slider-label" data-role="tlabel">t = 0.50</span>
        <input class="rf-slider" type="range" min="0" max="1" step="0.005" value="0.5" data-role="slider" />
      </div>
      <span class="rf-hint">Click left/right side to reposition x₀ or x₁</span>
    `,
  });

  let p0 = [175, 200];
  let p1 = [605, 88];
  let t = 0.5;
  const slider = controls.querySelector('[data-role="slider"]');
  const tlabel = controls.querySelector('[data-role="tlabel"]');
  const playBtn = controls.querySelector('[data-action="play"]');

  function render() {
    ctx.clearRect(0, 0, W, H);
    ctx.fillStyle = C.bg;
    ctx.fillRect(0, 0, W, H);
    drawSubtleGrid(ctx, 0, 0, W, H, 34);

    // Subtle background source/target clusters
    drawDots(ctx, data.vis.source.slice(0, 90), (x, y) => [175 + x * 46, 150 - y * 46], C.source, 2, 0.2);
    drawDots(ctx, data.vis.target.slice(0, 140), (x, y) => [605 + x * 46, 150 - y * 46], C.target, 2, 0.2);

    // Full linear segment
    ctx.save();
    ctx.strokeStyle = C.border;
    ctx.lineWidth = 2.5;
    ctx.setLineDash([6, 5]);
    ctx.beginPath();
    ctx.moveTo(p0[0], p0[1]);
    ctx.lineTo(p1[0], p1[1]);
    ctx.stroke();
    ctx.restore();

    const xt = p0[0] * (1 - t) + p1[0] * t;
    const yt = p0[1] * (1 - t) + p1[1] * t;

    // Traversed straight line
    ctx.save();
    ctx.strokeStyle = C.rf;
    ctx.lineWidth = 3.2;
    ctx.beginPath();
    ctx.moveTo(p0[0], p0[1]);
    ctx.lineTo(xt, yt);
    ctx.stroke();
    ctx.restore();

    // Constant velocity arrow u_t = x1 - x0 (scaled)
    const vx = (p1[0] - p0[0]) * 0.24;
    const vy = (p1[1] - p0[1]) * 0.24;
    drawArrow(ctx, xt, yt, xt + vx, yt + vy, C.target, 2.8, 10);

    // Endpoints and x_t
    ctx.fillStyle = C.source;
    ctx.beginPath(); ctx.arc(p0[0], p0[1], 7, 0, Math.PI * 2); ctx.fill();
    drawSmallTag(ctx, "x₀", p0[0], p0[1] + 22, C.source);

    ctx.fillStyle = C.target;
    ctx.beginPath(); ctx.arc(p1[0], p1[1], 7, 0, Math.PI * 2); ctx.fill();
    drawSmallTag(ctx, "x₁", p1[0], p1[1] - 14, C.target);

    ctx.fillStyle = C.rf;
    ctx.beginPath(); ctx.arc(xt, yt, 7.5, 0, Math.PI * 2); ctx.fill();
    ctx.strokeStyle = C.bg; ctx.lineWidth = 2; ctx.stroke();
    drawSmallTag(ctx, "x_t", xt, yt - 15, C.rf);
    drawSmallTag(ctx, "u_t = x₁ - x₀", xt + vx + 8, yt + vy - 10, C.target, "left");

    slider.value = t.toFixed(3);
    tlabel.textContent = `t = ${t.toFixed(2)}`;
    badgeRefs.eq.textContent = `x_t = ${(1 - t).toFixed(2)}·x₀ + ${t.toFixed(2)}·x₁`;
  }

  const loop = createLoopController(container, (dt) => {
    t = (t + dt * 0.28) % 1;
    render();
  });

  playBtn.addEventListener("click", () => {
    const p = !loop.isPlaying();
    loop.setPlaying(p);
    playBtn.textContent = p ? "Pause" : "Play";
  });
  slider.addEventListener("input", () => {
    loop.setPlaying(false);
    playBtn.textContent = "Play";
    t = parseFloat(slider.value);
    render();
  });
  canvas.addEventListener("click", (e) => {
    const [mx, my] = canvasPointerPos(canvas, e, W, H);
    if (mx < W / 2) p0 = [Math.max(40, Math.min(W / 2 - 40, mx)), Math.max(40, Math.min(H - 40, my))];
    else p1 = [Math.max(W / 2 + 40, Math.min(W - 40, mx)), Math.max(40, Math.min(H - 40, my))];
    render();
  });

  render();
  return () => loop.destroy();
}

// ---------- FIGURE 7: Conditional Velocity Field u_t(x | x_1) ----------
function mountConditionalField(container, data) {
  const C = getThemeColors(container);
  const W = 780, H = 330;

  const { canvas, ctx, badgeRefs } = createWidgetShell(container, {
    width: W, height: H,
    legend: [
      { label: "Source Grid / Samples", color: C.source },
      { label: "Target Distribution p₁", color: C.target },
      { label: "Conditional Velocity u_t(x | x₁) = (x₁ - x)/(1 - t)  (t < 1)", color: C.rf, type: "line" },
    ],
    badges: [{ id: "tgt", text: "x₁ = (0.58, 0.58)" }],
    controlsHtml: `<span class="rf-hint">Click anywhere on the canvas to move the conditioned target point x₁</span>`,
  });

  const mapFn = makeCenteredMapper(W / 2, H / 2, 108);
  let targetPt = [0.58, 0.58];

  function render() {
    ctx.clearRect(0, 0, W, H);
    ctx.fillStyle = C.bg;
    ctx.fillRect(0, 0, W, H);
    drawSubtleGrid(ctx, 0, 0, W, H, 36);

    drawDots(ctx, data.vis.target.slice(0, 320), mapFn, C.target, 2.4, 0.25);

    // Arrow grid pointing straight toward targetPt
    const gx = 11, gy = 7;
    for (let ix = 0; ix < gx; ix++) {
      for (let iy = 0; iy < gy; iy++) {
        const x = -2.3 + (4.6 * ix) / (gx - 1);
        const y = -1.2 + (2.4 * iy) / (gy - 1);
        const dx = targetPt[0] - x;
        const dy = targetPt[1] - y;
        const dist = Math.hypot(dx, dy);
        if (dist < 0.14) continue;
        const [sx, sy] = mapFn(x, y);
        const scale = Math.min(0.32, 0.22 * dist);
        const [ex, ey] = mapFn(x + (dx / dist) * scale, y + (dy / dist) * scale);
        drawArrow(ctx, sx, sy, ex, ey, C.rf, 1.7, 6.5);
      }
    }

    // Selected target point x1
    const [tx, ty] = mapFn(targetPt[0], targetPt[1]);
    ctx.save();
    ctx.fillStyle = "rgba(37, 99, 235, 0.16)";
    ctx.beginPath(); ctx.arc(tx, ty, 16, 0, Math.PI * 2); ctx.fill();
    ctx.fillStyle = C.target;
    ctx.beginPath(); ctx.arc(tx, ty, 6.5, 0, Math.PI * 2); ctx.fill();
    ctx.strokeStyle = C.bg; ctx.lineWidth = 2; ctx.stroke();
    drawSmallTag(ctx, "x₁", tx + 14, ty - 10, C.target, "left");
    ctx.restore();

    badgeRefs.tgt.textContent = `x₁ = (${targetPt[0].toFixed(2)}, ${targetPt[1].toFixed(2)})`;
  }

  canvas.addEventListener("click", (e) => {
    const [mx, my] = canvasPointerPos(canvas, e, W, H);
    targetPt = [
      Math.max(-2.2, Math.min(2.2, (mx - W / 2) / 108)),
      Math.max(-1.25, Math.min(1.25, (H / 2 - my) / 108)),
    ];
    render();
  });

  render();
  return () => {};
}

// ---------- FIGURE 8: Conditional Flow Matching Objective ----------
function mountCfmObjective(container, data) {
  const C = getThemeColors(container);
  const { fm } = data.models;
  const W = 800, H = 320;

  const { canvas, ctx, controls, badgeRefs } = createWidgetShell(container, {
    width: W, height: H,
    legend: [
      { label: "Conditional Target u_t = x₁ - x₀", color: C.target, type: "line" },
      { label: "Learned Marginal v_θ(x_t, t)", color: C.fm, type: "line" },
      { label: "Squared Error ‖v_θ - u_t‖²", color: C.error, type: "line" },
    ],
    badges: [{ id: "loss", text: "‖v_θ - u_t‖² = 0.00" }],
    controlsHtml: `
      <button class="rf-btn" data-action="play">Pause</button>
      <div class="rf-slider-wrap">
        <span class="rf-slider-label" data-role="tlabel">t = 0.40</span>
        <input class="rf-slider" type="range" min="0.05" max="0.95" step="0.01" value="0.40" data-role="slider" />
      </div>
      <button class="rf-btn" data-action="resample">New (x₀, x₁) Pair</button>
      <span class="rf-hint">v_θ sees only (x_t, t), never x₁ directly</span>
    `,
  });

  const mapFn = makeCenteredMapper(W / 2, H / 2, 108);
  let x0 = [-0.65, -0.25];
  let x1 = [0.62, 0.56];
  let t = 0.4;

  const slider = controls.querySelector('[data-role="slider"]');
  const tlabel = controls.querySelector('[data-role="tlabel"]');
  const playBtn = controls.querySelector('[data-action="play"]');

  function render() {
    ctx.clearRect(0, 0, W, H);
    ctx.fillStyle = C.bg;
    ctx.fillRect(0, 0, W, H);
    drawSubtleGrid(ctx, 0, 0, W, H, 36);

    drawDots(ctx, data.vis.source.slice(0, 140), mapFn, C.source, 2.0, 0.16);
    drawDots(ctx, data.vis.target.slice(0, 260), mapFn, C.target, 2.2, 0.22);

    const xt = [x0[0] * (1 - t) + x1[0] * t, x0[1] * (1 - t) + x1[1] * t];
    const uTrue = [x1[0] - x0[0], x1[1] - x0[1]];
    const vPred = evalVelocity(fm, xt[0], xt[1], t);
    const errSq = (vPred[0] - uTrue[0]) ** 2 + (vPred[1] - uTrue[1]) ** 2;

    const [s0x, s0y] = mapFn(x0[0], x0[1]);
    const [s1x, s1y] = mapFn(x1[0], x1[1]);
    const [stx, sty] = mapFn(xt[0], xt[1]);

    // Dashed linear chord x0 -> x1
    ctx.save();
    ctx.strokeStyle = C.border;
    ctx.lineWidth = 2;
    ctx.setLineDash([5, 5]);
    ctx.beginPath(); ctx.moveTo(s0x, s0y); ctx.lineTo(s1x, s1y); ctx.stroke();
    ctx.restore();

    const vScale = 0.45;
    const [ux, uy] = mapFn(xt[0] + uTrue[0] * vScale, xt[1] + uTrue[1] * vScale);
    const [vx, vy] = mapFn(xt[0] + vPred[0] * vScale, xt[1] + vPred[1] * vScale);

    // Error vector between tips
    ctx.save();
    ctx.strokeStyle = C.error;
    ctx.lineWidth = 2.2;
    ctx.setLineDash([4, 3]);
    ctx.beginPath(); ctx.moveTo(vx, vy); ctx.lineTo(ux, uy); ctx.stroke();
    ctx.restore();

    drawArrow(ctx, stx, sty, ux, uy, C.target, 2.8, 10);
    drawArrow(ctx, stx, sty, vx, vy, C.fm, 2.8, 10);

    // Points
    ctx.fillStyle = C.source;
    ctx.beginPath(); ctx.arc(s0x, s0y, 5.5, 0, Math.PI * 2); ctx.fill();
    drawSmallTag(ctx, "x₀", s0x - 14, s0y + 4, C.source, "right");

    ctx.fillStyle = C.target;
    ctx.beginPath(); ctx.arc(s1x, s1y, 5.5, 0, Math.PI * 2); ctx.fill();
    drawSmallTag(ctx, "x₁", s1x + 12, s1y + 4, C.target, "left");

    ctx.fillStyle = C.text;
    ctx.beginPath(); ctx.arc(stx, sty, 5.5, 0, Math.PI * 2); ctx.fill();
    drawSmallTag(ctx, "x_t", stx, sty + 18, C.text);
    drawSmallTag(ctx, "u_t", ux + 8, uy - 4, C.target, "left");
    drawSmallTag(ctx, "v_θ", vx + 8, vy + 12, C.fm, "left");

    slider.value = t.toFixed(2);
    tlabel.textContent = `t = ${t.toFixed(2)}`;
    badgeRefs.loss.textContent = `‖v_θ - u_t‖² = ${errSq.toFixed(2)}`;
  }

  const loop = createLoopController(container, (dt) => {
    t += dt * 0.22;
    if (t > 0.95) t = 0.05;
    render();
  });

  playBtn.addEventListener("click", () => {
    const p = !loop.isPlaying();
    loop.setPlaying(p);
    playBtn.textContent = p ? "Pause" : "Play";
  });
  slider.addEventListener("input", () => {
    loop.setPlaying(false);
    playBtn.textContent = "Play";
    t = parseFloat(slider.value);
    render();
  });
  controls.querySelector('[data-action="resample"]').addEventListener("click", () => {
    x0 = [randNormal(0.62), randNormal(0.62)];
    const pick = data.vis.target[Math.floor(Math.random() * data.vis.target.length)];
    x1 = [pick[0], pick[1]];
    render();
  });

  render();
  return () => loop.destroy();
}

// ---------- FIGURE 9: Superimposed 2D Curvature View ----------
function mountSuperimposedCurvature(container, data) {
  const C = getThemeColors(container);
  const { fm } = data.models;
  const W = 780, H = 380;

  const { canvas, ctx, controls, badgeRefs } = createWidgetShell(container, {
    width: W, height: H,
    legend: [
      { label: "Source p₀", color: C.source },
      { label: "Target p₁", color: C.target },
      { label: "Curved FM ODE Paths", color: C.fm, type: "line" },
    ],
    badges: [{ id: "ratio", text: `Mean arc/chord = ${data.meta.metrics.fm.straightness_ratio.toFixed(2)}×`, cls: "rf-pill-fm" }],
    controlsHtml: `
      <button class="rf-btn" data-action="play">Pause</button>
      <button class="rf-btn" data-action="clear">Reset Paths</button>
      <span class="rf-hint">Tap anywhere on the 2D plane to trace live curved ODE paths</span>
    `,
  });

  const mapFn = makeCenteredMapper(W / 2, H / 2, 114);
  let paths = data.vis.highlight_x0.map(([x, y]) => integrateEuler(fm, x, y, 40));
  let t = 0.88;
  let hold = 0;
  const playBtn = controls.querySelector('[data-action="play"]');

  function render() {
    ctx.clearRect(0, 0, W, H);
    ctx.fillStyle = C.bg;
    ctx.fillRect(0, 0, W, H);
    drawSubtleGrid(ctx, 0, 0, W, H, 38);

    drawDots(ctx, data.vis.source.slice(0, 180), mapFn, C.source, 2.2, 0.22);
    drawDots(ctx, data.vis.target.slice(0, 320), mapFn, C.target, 2.6, 0.32);

    for (const pts of paths) {
      // Ghost full path
      ctx.save();
      ctx.strokeStyle = C.fm;
      ctx.globalAlpha = 0.22;
      ctx.lineWidth = 1.6;
      ctx.beginPath();
      for (let k = 0; k < pts.length; k++) {
        const [sx, sy] = mapFn(pts[k][0], pts[k][1]);
        if (k === 0) ctx.moveTo(sx, sy); else ctx.lineTo(sx, sy);
      }
      ctx.stroke();

      // Animated active portion
      const maxI = Math.floor(t * (pts.length - 1));
      ctx.globalAlpha = 0.92;
      ctx.lineWidth = 2.4;
      ctx.beginPath();
      for (let k = 0; k <= maxI; k++) {
        const [sx, sy] = mapFn(pts[k][0], pts[k][1]);
        if (k === 0) ctx.moveTo(sx, sy); else ctx.lineTo(sx, sy);
      }
      const [cx, cy] = sampleTrajectoryAt(pts, t);
      const [csx, csy] = mapFn(cx, cy);
      ctx.lineTo(csx, csy);
      ctx.stroke();

      ctx.fillStyle = C.fm;
      ctx.beginPath(); ctx.arc(csx, csy, 4.2, 0, Math.PI * 2); ctx.fill();
      ctx.strokeStyle = C.bg; ctx.lineWidth = 1.4; ctx.stroke();
      ctx.restore();
    }
  }

  const loop = createLoopController(container, (dt) => {
    if (hold > 0) {
      hold -= dt;
      if (hold <= 0) t = 0;
    } else {
      t += dt * 0.30;
      if (t >= 1) { t = 1; hold = 1.2; }
    }
    render();
  });

  playBtn.addEventListener("click", () => {
    const p = !loop.isPlaying();
    loop.setPlaying(p);
    playBtn.textContent = p ? "Pause" : "Play";
  });
  controls.querySelector('[data-action="clear"]').addEventListener("click", () => {
    paths = data.vis.highlight_x0.map(([x, y]) => integrateEuler(fm, x, y, 40));
    t = 0; hold = 0; render();
  });
  canvas.addEventListener("click", (e) => {
    const [mx, my] = canvasPointerPos(canvas, e, W, H);
    const x0 = Math.max(-1.6, Math.min(1.6, (mx - W / 2) / 114));
    const y0 = Math.max(-1.6, Math.min(1.6, (H / 2 - my) / 114));
    paths.push(integrateEuler(fm, x0, y0, 40));
    if (paths.length > 20) paths.shift();
    t = 0.05; hold = 0; render();
  });

  render();
  return () => loop.destroy();
}

// ---------- FIGURE 10: High vs Low Curvature Euler Discretization Error ----------
function mountCurvatureVsEuler(container) {
  const C = getThemeColors(container);
  const W = 820, H = 310;

  const { ctx, controls, badgeRefs } = createWidgetShell(container, {
    width: W, height: H, staticCursor: true,
    legend: [
      { label: "Exact Analytical Solution", color: C.text, type: "line" },
      { label: "Euler Approximation (N steps)", color: C.fm, type: "line" },
      { label: "Endpoint Discretization Error", color: C.error, type: "line" },
    ],
    badges: [
      { id: "errHi", text: "High-curv err: 0.00", cls: "rf-pill-fm" },
      { id: "errLo", text: "Low-curv err: 0.00", cls: "rf-pill-rf" },
    ],
    controlsHtml: `
      <div class="rf-slider-wrap">
        <span class="rf-slider-label" data-role="nlabel">Steps N = 4</span>
        <input class="rf-slider" type="range" min="1" max="16" step="1" value="4" data-role="nslider" />
      </div>
      <span class="rf-hint">Drag N from 1 to 16 to compare local truncation error accumulation</span>
    `,
  });

  // High curvature: y'(t) = 2.6 * cos(2.2 * pi * t) + 0.5 -> sharp S-wave
  // Low curvature:  y'(t) = 0.95 + 0.12 * cos(pi * t)    -> nearly straight ramp
  const exactHi = (t) => (2.6 / (2.2 * Math.PI)) * Math.sin(2.2 * Math.PI * t) + 0.5 * t;
  const derivHi = (t) => 2.6 * Math.cos(2.2 * Math.PI * t) + 0.5;
  const exactLo = (t) => 0.95 * t + (0.12 / Math.PI) * Math.sin(Math.PI * t);
  const derivLo = (t) => 0.95 + 0.12 * Math.cos(Math.PI * t);

  let N = 4;
  const nslider = controls.querySelector('[data-role="nslider"]');
  const nlabel = controls.querySelector('[data-role="nlabel"]');

  function drawSide(xStart, panelW, title, accent, exactFn, derivFn) {
    drawSubtleGrid(ctx, xStart, 0, panelW, H, 32);
    drawPanelLabel(ctx, title, xStart + 18, 28, accent);

    const padL = 44, padR = 28, padT = 52, padB = 40;
    const plotW = panelW - padL - padR;
    const plotH = H - padT - padB;
    const toScreen = (t, y) => [
      xStart + padL + t * plotW,
      padT + plotH * 0.72 - y * (plotH * 0.52),
    ];

    // Axes
    ctx.save();
    ctx.strokeStyle = C.border;
    ctx.lineWidth = 1.2;
    ctx.beginPath();
    ctx.moveTo(xStart + padL, padT);
    ctx.lineTo(xStart + padL, H - padB);
    ctx.lineTo(xStart + panelW - padR, H - padB);
    ctx.stroke();
    ctx.restore();
    drawSmallTag(ctx, "t = 0", xStart + padL, H - 16, C.muted);
    drawSmallTag(ctx, "t = 1", xStart + panelW - padR, H - 16, C.muted);

    // Exact curve
    ctx.save();
    ctx.strokeStyle = C.text;
    ctx.lineWidth = 2.6;
    ctx.beginPath();
    for (let i = 0; i <= 120; i++) {
      const ti = i / 120;
      const [sx, sy] = toScreen(ti, exactFn(ti));
      if (i === 0) ctx.moveTo(sx, sy); else ctx.lineTo(sx, sy);
    }
    ctx.stroke();
    ctx.restore();

    // Euler approximation
    const dt = 1 / N;
    let y = exactFn(0);
    const ePts = [[0, y]];
    for (let k = 0; k < N; k++) {
      y += dt * derivFn(k * dt);
      ePts.push([(k + 1) * dt, y]);
    }

    for (let k = 0; k < N; k++) {
      const [sx1, sy1] = toScreen(ePts[k][0], ePts[k][1]);
      const [sx2, sy2] = toScreen(ePts[k + 1][0], ePts[k + 1][1]);
      drawArrow(ctx, sx1, sy1, sx2, sy2, C.fm, 2.4, 8);
      ctx.fillStyle = C.fm;
      ctx.beginPath(); ctx.arc(sx1, sy1, 3.5, 0, Math.PI * 2); ctx.fill();
    }

    const [exEnd, eyEnd] = toScreen(1, exactFn(1));
    const [euEnd, euYEnd] = toScreen(1, ePts[N][1]);
    ctx.save();
    ctx.strokeStyle = C.error;
    ctx.lineWidth = 2.4;
    ctx.setLineDash([4, 3]);
    ctx.beginPath(); ctx.moveTo(exEnd, eyEnd); ctx.lineTo(euEnd, euYEnd); ctx.stroke();
    ctx.restore();

    ctx.fillStyle = C.fm;
    ctx.beginPath(); ctx.arc(euEnd, euYEnd, 5, 0, Math.PI * 2); ctx.fill();

    return Math.abs(ePts[N][1] - exactFn(1));
  }

  function render() {
    ctx.clearRect(0, 0, W, H);
    ctx.fillStyle = C.bg;
    ctx.fillRect(0, 0, W, H);

    const eHi = drawSide(0, W / 2, "High-Curvature Trajectory", C.fm, exactHi, derivHi);
    const eLo = drawSide(W / 2, W / 2, "Low-Curvature (Near-Straight) Trajectory", C.rf, exactLo, derivLo);

    ctx.strokeStyle = C.border;
    ctx.lineWidth = 1.5;
    ctx.beginPath(); ctx.moveTo(W / 2, 0); ctx.lineTo(W / 2, H); ctx.stroke();

    nlabel.textContent = `Steps N = ${N}`;
    badgeRefs.errHi.textContent = `High-curv err: ${eHi.toFixed(3)}`;
    badgeRefs.errLo.textContent = `Low-curv err: ${eLo.toFixed(3)}`;
  }

  nslider.addEventListener("input", () => {
    N = parseInt(nslider.value, 10);
    render();
  });

  render();
  return () => {};
}

// ---------- Shared Coupling Renderer (FIGURES 11 & 12) ----------
function mountCouplingWidget(container, data, mode) {
  const C = getThemeColors(container);
  const W = 820, H = 310;
  const isOT = mode === "ot";
  const lineCol = isOT ? C.ot : C.fm;
  const cData = data.vis.coupling;

  let perm = isOT ? [...cData.ot_perm] : [...cData.independent_perm];
  let hoverIdx = -1;

  function calcCost() {
    let s = 0;
    for (let i = 0; i < cData.source.length; i++) {
      const a = cData.source[i];
      const b = cData.target[perm[i]];
      s += (a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2;
    }
    return s / cData.source.length;
  }

  const { canvas, ctx, controls, badgeRefs } = createWidgetShell(container, {
    width: W, height: H,
    legend: [
      { label: "Source x₀ ~ p₀", color: C.source },
      { label: "Target x₁ ~ p₁", color: C.target },
      { label: isOT ? "Optimal Transport Pairing" : "Random Independent Pairing", color: lineCol, type: "line" },
    ],
    badges: [
      { id: "cost", text: `Mean ‖x₁ - x₀‖² = ${calcCost().toFixed(3)}`, cls: isOT ? "rf-pill-rf" : "rf-pill-fm" },
    ],
    controlsHtml: isOT
      ? `<span class="rf-hint">Hover over any source or target point to inspect its OT partner</span>`
      : `<button class="rf-btn" data-action="shuffle">Resample Random Coupling</button><span class="rf-hint">Hover over any point to trace its random partner</span>`,
  });

  const mapL = (x, y) => [175 + x * 62, 158 - y * 62];
  const mapR = (x, y) => [645 + x * 62, 158 - y * 62];

  function render() {
    ctx.clearRect(0, 0, W, H);
    ctx.fillStyle = C.bg;
    ctx.fillRect(0, 0, W, H);
    drawSubtleGrid(ctx, 0, 0, W, H, 36);

    drawSmallTag(ctx, "Source p₀", 175, H - 14, C.source);
    drawSmallTag(ctx, "Target p₁", 645, H - 14, C.target);

    for (let i = 0; i < cData.source.length; i++) {
      const [x0, y0] = mapL(cData.source[i][0], cData.source[i][1]);
      const [x1, y1] = mapR(cData.target[perm[i]][0], cData.target[perm[i]][1]);
      const isHi = hoverIdx === i;

      ctx.save();
      ctx.strokeStyle = lineCol;
      ctx.lineWidth = isHi ? 3.2 : 1.3;
      ctx.globalAlpha = hoverIdx === -1 ? (isOT ? 0.58 : 0.44) : (isHi ? 0.98 : 0.1);
      ctx.beginPath(); ctx.moveTo(x0, y0); ctx.lineTo(x1, y1); ctx.stroke();
      ctx.restore();
    }

    for (let i = 0; i < cData.source.length; i++) {
      const [x0, y0] = mapL(cData.source[i][0], cData.source[i][1]);
      const [x1, y1] = mapR(cData.target[perm[i]][0], cData.target[perm[i]][1]);
      const isHi = hoverIdx === i;

      ctx.fillStyle = C.source;
      ctx.globalAlpha = hoverIdx === -1 || isHi ? 0.92 : 0.3;
      ctx.beginPath(); ctx.arc(x0, y0, isHi ? 6.2 : 4.0, 0, Math.PI * 2); ctx.fill();

      ctx.fillStyle = C.target;
      ctx.beginPath(); ctx.arc(x1, y1, isHi ? 6.2 : 4.0, 0, Math.PI * 2); ctx.fill();
    }
    ctx.globalAlpha = 1;
    badgeRefs.cost.textContent = `Mean ‖x₁ - x₀‖² = ${calcCost().toFixed(3)}`;
  }

  canvas.addEventListener("mousemove", (e) => {
    const [mx, my] = canvasPointerPos(canvas, e, W, H);
    let best = -1, bestD = 18;
    for (let i = 0; i < cData.source.length; i++) {
      const [x0, y0] = mapL(cData.source[i][0], cData.source[i][1]);
      const [x1, y1] = mapR(cData.target[perm[i]][0], cData.target[perm[i]][1]);
      const d = Math.min(Math.hypot(mx - x0, my - y0), Math.hypot(mx - x1, my - y1));
      if (d < bestD) { bestD = d; best = i; }
    }
    if (best !== hoverIdx) { hoverIdx = best; render(); }
  });
  canvas.addEventListener("mouseleave", () => { hoverIdx = -1; render(); });

  const shufBtn = controls?.querySelector('[data-action="shuffle"]');
  if (shufBtn) {
    shufBtn.addEventListener("click", () => {
      for (let i = perm.length - 1; i > 0; i--) {
        const j = Math.floor(Math.random() * (i + 1));
        [perm[i], perm[j]] = [perm[j], perm[i]];
      }
      render();
    });
  }

  render();
  return () => {};
}

// ---------- FIGURE 13: Intersecting Paths, Conditional Expectation & 1-Step Dead-Zone Landing ----------
function mountCrossingPaths(container) {
  const C = getThemeColors(container);
  const W = 800, H = 325;

  const { ctx, controls, badgeRefs } = createWidgetShell(container, {
    width: W, height: H, staticCursor: true,
    legend: [
      { label: "Conflicting Velocities u_t⁽¹⁾, u_t⁽²⁾", color: C.target, type: "line" },
      { label: "Optimal L² Velocity v*(x_t, t)", color: C.rf, type: "line" },
      { label: "1-Step Landing (Dead Zone)", color: C.error },
    ],
    badges: [
      { id: "angle", text: "Crossing angle = 68°" },
      { id: "gap", text: "Dead-zone gap = 0.56", cls: "rf-pill-fm" },
    ],
    controlsHtml: `
      <div class="rf-slider-wrap">
        <span class="rf-slider-label" data-role="alabel">Spread: 68°</span>
        <input class="rf-slider" type="range" min="15" max="125" step="1" value="68" data-role="aslider" />
      </div>
      <button class="rf-btn active" data-action="toggle-landing">Show 1-Step Landing</button>
      <span class="rf-hint">Adjust crossing angle to see the 1-step Euler landing fall into the dead zone</span>
    `,
  });

  let deg = 68;
  let showLanding = true;
  const aslider = controls.querySelector('[data-role="aslider"]');
  const alabel = controls.querySelector('[data-role="alabel"]');
  const landingBtn = controls.querySelector('[data-action="toggle-landing"]');

  function render() {
    ctx.clearRect(0, 0, W, H);
    ctx.fillStyle = C.bg;
    ctx.fillRect(0, 0, W, H);
    drawSubtleGrid(ctx, 0, 0, W, H, 34);

    const cx = W * 0.48, cy = H / 2;
    const rad = (deg * Math.PI) / 180 / 2;
    const halfLen = 220;

    // Pair 1: bottom-left -> top-right
    const a0 = [cx - Math.cos(rad) * halfLen, cy + Math.sin(rad) * halfLen];
    const a1 = [cx + Math.cos(rad) * halfLen, cy - Math.sin(rad) * halfLen];
    // Pair 2: top-left -> bottom-right
    const b0 = [cx - Math.cos(rad) * halfLen, cy - Math.sin(rad) * halfLen];
    const b1 = [cx + Math.cos(rad) * halfLen, cy + Math.sin(rad) * halfLen];

    // Exact 1-step landing from crossing t = 0.5 along v*(x_t, t):
    // x_hat_1 = x_t + (1 - 0.5) * v*(x_t, 0.5) = 0.5 * (a1 + b1)
    const landX = 0.5 * (a1[0] + b1[0]);
    const landY = 0.5 * (a1[1] + b1[1]);
    const normGap = Math.sin(rad); // normalized distance from valid modes (0 at 0°, 1 at 180°)

    // Full linear interpolation chords
    ctx.save();
    ctx.strokeStyle = C.border;
    ctx.lineWidth = 2.2;
    ctx.setLineDash([6, 5]);
    ctx.beginPath(); ctx.moveTo(a0[0], a0[1]); ctx.lineTo(a1[0], a1[1]); ctx.stroke();
    ctx.beginPath(); ctx.moveTo(b0[0], b0[1]); ctx.lineTo(b1[0], b1[1]); ctx.stroke();
    ctx.restore();

    // Two conflicting conditional velocities at (cx, cy)
    const vLen = 112;
    const u1 = [Math.cos(rad) * vLen, -Math.sin(rad) * vLen];
    const u2 = [Math.cos(rad) * vLen, Math.sin(rad) * vLen];
    const vAvg = [(u1[0] + u2[0]) / 2, (u1[1] + u2[1]) / 2];

    // Optional 1-step Euler landing projection straight into the dead zone
    if (showLanding) {
      // Shaded dead-zone corridor between valid targets a1 and b1
      ctx.save();
      ctx.strokeStyle = "rgba(220, 38, 38, 0.22)";
      ctx.lineWidth = 1.5;
      ctx.setLineDash([3, 3]);
      ctx.beginPath();
      ctx.moveTo(a1[0], a1[1]);
      ctx.lineTo(b1[0], b1[1]);
      ctx.stroke();

      // Dashed 1-step Euler rollout from crossing -> midpoint landing
      ctx.strokeStyle = C.error;
      ctx.lineWidth = 2.2;
      ctx.setLineDash([6, 4]);
      ctx.beginPath();
      ctx.moveTo(cx + vAvg[0], cy + vAvg[1]);
      ctx.lineTo(landX, landY);
      ctx.stroke();

      // Off-manifold crimson bullseye marker
      ctx.setLineDash([]);
      ctx.fillStyle = "rgba(220, 38, 38, 0.14)";
      ctx.beginPath(); ctx.arc(landX, landY, 15, 0, Math.PI * 2); ctx.fill();
      ctx.strokeStyle = C.error;
      ctx.lineWidth = 2.4;
      ctx.beginPath(); ctx.arc(landX, landY, 6.5, 0, Math.PI * 2); ctx.stroke();
      ctx.fillStyle = C.bg;
      ctx.fill();
      ctx.fillStyle = C.error;
      ctx.beginPath(); ctx.arc(landX, landY, 2.5, 0, Math.PI * 2); ctx.fill();

      drawSmallTag(ctx, "1-step landing", landX + 18, landY - 3, C.error, "left");
      drawSmallTag(ctx, "(off-manifold dead zone)", landX + 18, landY + 12, C.error, "left");
      ctx.restore();
    }

    // Parallelogram helper dashed lines
    ctx.save();
    ctx.strokeStyle = "rgba(5, 150, 105, 0.35)";
    ctx.setLineDash([4, 4]);
    ctx.beginPath();
    ctx.moveTo(cx + u1[0], cy + u1[1]); ctx.lineTo(cx + vAvg[0], cy + vAvg[1]);
    ctx.moveTo(cx + u2[0], cy + u2[1]); ctx.lineTo(cx + vAvg[0], cy + vAvg[1]);
    ctx.stroke();
    ctx.restore();

    drawArrow(ctx, cx, cy, cx + u1[0], cy + u1[1], C.target, 3.0, 10);
    drawArrow(ctx, cx, cy, cx + u2[0], cy + u2[1], C.target, 3.0, 10);
    drawArrow(ctx, cx, cy, cx + vAvg[0], cy + vAvg[1], C.rf, 3.6, 11);

    // Endpoints
    for (const [pt, lbl, col] of [
      [a0, "x₀⁽¹⁾", C.source], [a1, "x₁⁽¹⁾", C.target],
      [b0, "x₀⁽²⁾", C.source], [b1, "x₁⁽²⁾", C.target],
    ]) {
      ctx.fillStyle = col;
      ctx.beginPath(); ctx.arc(pt[0], pt[1], 6, 0, Math.PI * 2); ctx.fill();
      drawSmallTag(ctx, lbl, pt[0], pt[1] + (pt[1] > cy ? 20 : -12), col);
    }

    // Intersection point
    ctx.fillStyle = C.error;
    ctx.beginPath(); ctx.arc(cx, cy, 6.5, 0, Math.PI * 2); ctx.fill();
    ctx.strokeStyle = C.bg; ctx.lineWidth = 2; ctx.stroke();
    drawSmallTag(ctx, "Crossing (x_t, t)", cx - 14, cy + 4, C.error, "right");

    drawSmallTag(ctx, "u_t⁽¹⁾", cx + u1[0] + 10, cy + u1[1], C.target, "left");
    drawSmallTag(ctx, "u_t⁽²⁾", cx + u2[0] + 10, cy + u2[1] + 4, C.target, "left");
    drawSmallTag(ctx, "v*(x_t, t)", cx + vAvg[0] + 8, cy - 10, C.rf, "left");

    alabel.textContent = `Spread: ${deg}°`;
    badgeRefs.angle.textContent = `Crossing angle = ${deg}°`;
    badgeRefs.gap.textContent = `Dead-zone gap = ${normGap.toFixed(2)}`;
  }

  aslider.addEventListener("input", () => {
    deg = parseInt(aslider.value, 10);
    render();
  });
  landingBtn.addEventListener("click", () => {
    showLanding = !showLanding;
    landingBtn.classList.toggle("active", showLanding);
    render();
  });

  render();
  return () => {};
}

// ---------- FIGURE 14: Induced Coupling Untangling (Animated 3-Stage Morph + Manual Toggle) ----------
function mountInducedCoupling(container, data) {
  const C = getThemeColors(container);
  const { fm } = data.models;
  const W = 820, H = 330;
  const cData = data.vis.coupling;

  // Precompute 1-FM ODE trajectories for the 36 coupling source points
  const odeTrajs = cData.source.map(([x, y]) => integrateEuler(fm, x, y, 28));

  const { canvas, ctx, controls, badgeRefs } = createWidgetShell(container, {
    width: W, height: H,
    legend: [
      { label: "Source x₀", color: C.source },
      { label: "Target x₁", color: C.target },
      { label: "Tangled / Curved (Stages 1–2)", color: C.fm, type: "line" },
      { label: "Induced Straight Chords (Stage 3)", color: C.rf, type: "line" },
    ],
    badges: [
      { id: "stage", text: "Stage 1: Independent Coupling (cost 1.584)", cls: "rf-pill-fm" },
    ],
    controlsHtml: `
      <button class="rf-btn" data-action="play">Pause</button>
      <div class="rf-btn-group">
        <button class="rf-btn active" data-mode="0">1. Independent</button>
        <button class="rf-btn" data-mode="1">2. 1-FM ODE Flow</button>
        <button class="rf-btn" data-mode="2">3. Induced Straight Chords</button>
      </div>
      <span class="rf-hint">Auto-cycles through all 3 stages · click a stage or hover any point</span>
    `,
  });

  const mapFn = makeTransportMapper(165, 655, 166, 60);
  let mode = 0;         // 0 = independent, 1 = curved FM ODE, 2 = induced straight chords
  let blend = 0;        // smooth morph coordinate in [0, 2]
  let autoCycle = true; // auto-advances 0 -> 1 -> 2 -> 0
  let stageTimer = 0;
  let pulseT = 0;       // moving beads gliding along curves
  let hoverIdx = -1;

  const stageMeta = [
    ["Stage 1: Independent Coupling (cost 1.584)", "rf-pill-fm", "1. Random Independent Pairing — Paths Cross Heavily"],
    ["Stage 2: 1-FM ODE Paths (non-crossing)", "rf-pill-fm", "2. Deterministic 1-FM ODE — Trajectories Bend Instead of Crossing"],
    ["Stage 3: Induced Straight Chords (cost 0.199)", "rf-pill-rf", "3. Induced Coupling Chords (x₀, Φ₁(x₀)) — Untangled & 8.0× Lower Cost"],
  ];

  const buttons = Array.from(controls.querySelectorAll("[data-mode]"));
  const playBtn = controls.querySelector('[data-action="play"]');

  function setStage(nextMode, userInitiated = false) {
    mode = nextMode;
    stageTimer = 0;
    if (userInitiated) {
      autoCycle = false;
      playBtn.textContent = "Play";
    }
    buttons.forEach((b) => b.classList.toggle("active", parseInt(b.dataset.mode, 10) === mode));
    badgeRefs.stage.textContent = stageMeta[mode][0];
    badgeRefs.stage.className = `rf-pill ${stageMeta[mode][1]}`;
    // Guarantee loop runs until morph completes even when paused
    loop.setPlaying(true);
    render();
  }

  buttons.forEach((btn) => {
    btn.addEventListener("click", () => {
      setStage(parseInt(btn.dataset.mode, 10), true);
    });
  });

  function mixColorHex(hexA, hexB, alpha) {
    const t = Math.max(0, Math.min(1, alpha));
    const parse = (h) => [parseInt(h.slice(1, 3), 16), parseInt(h.slice(3, 5), 16), parseInt(h.slice(5, 7), 16)];
    if (!hexA.startsWith("#") || !hexB.startsWith("#")) return t > 0.5 ? hexB : hexA;
    const [r1, g1, b1] = parse(hexA);
    const [r2, g2, b2] = parse(hexB);
    return `rgb(${Math.round(r1 + (r2 - r1) * t)}, ${Math.round(g1 + (g2 - g1) * t)}, ${Math.round(b1 + (b2 - b1) * t)})`;
  }

  function render() {
    ctx.clearRect(0, 0, W, H);
    ctx.fillStyle = C.bg;
    ctx.fillRect(0, 0, W, H);
    drawSubtleGrid(ctx, 0, 0, W, H, 36);

    const activeAccent = blend > 1.35 ? C.rf : C.fm;
    drawPanelLabel(ctx, stageMeta[mode][2], 18, 26, activeAccent);
    drawSmallTag(ctx, "Source p₀ (t = 0)", 165, H - 14, C.source);
    drawSmallTag(ctx, "Target p₁ (t = 1)", 655, H - 14, C.target);

    const strokeCol = mixColorHex(C.fm, C.rf, Math.max(0, blend - 1));
    const n = cData.source.length;

    for (let i = 0; i < n; i++) {
      const sPt = cData.source[i];
      const indT = cData.target[cData.independent_perm[i]];
      const traj = odeTrajs[i];
      const endT = traj[traj.length - 1];
      const isHi = hoverIdx === i;

      ctx.save();
      ctx.lineWidth = isHi ? 3.0 : 1.55;
      ctx.strokeStyle = strokeCol;
      ctx.globalAlpha = hoverIdx === -1 ? 0.62 : (isHi ? 0.98 : 0.12);
      ctx.beginPath();

      const steps = traj.length - 1;
      let beadX = 0, beadY = 0;
      const beadK = Math.round(pulseT * steps);

      for (let k = 0; k <= steps; k++) {
        const tk = k / steps;
        const lx = sPt[0] * (1 - tk) + indT[0] * tk;
        const ly = sPt[1] * (1 - tk) + indT[1] * tk;
        const ox = traj[k][0];
        const oy = traj[k][1];
        const cx = sPt[0] * (1 - tk) + endT[0] * tk;
        const cy = sPt[1] * (1 - tk) + endT[1] * tk;

        let px, py;
        if (blend <= 1) {
          px = lx * (1 - blend) + ox * blend;
          py = ly * (1 - blend) + oy * blend;
        } else {
          const b2 = blend - 1;
          px = ox * (1 - b2) + cx * b2;
          py = oy * (1 - b2) + cy * b2;
        }
        const [sx, sy] = mapFn(px, py, tk);
        if (k === 0) ctx.moveTo(sx, sy); else ctx.lineTo(sx, sy);
        if (k === beadK) { beadX = sx; beadY = sy; }
      }
      ctx.stroke();

      // Gliding bead along paths so motion is always clear
      if (hoverIdx === -1 ? i % 3 === 0 : isHi) {
        ctx.fillStyle = strokeCol;
        ctx.globalAlpha = isHi ? 1.0 : 0.82;
        ctx.beginPath(); ctx.arc(beadX, beadY, isHi ? 4.4 : 2.8, 0, Math.PI * 2); ctx.fill();
      }

      // Endpoints
      const [s0x, s0y] = mapFn(sPt[0], sPt[1], 0);
      const txEnd = blend <= 1 ? indT[0] * (1 - blend) + endT[0] * blend : endT[0];
      const tyEnd = blend <= 1 ? indT[1] * (1 - blend) + endT[1] * blend : endT[1];
      const [s1x, s1y] = mapFn(txEnd, tyEnd, 1);

      ctx.globalAlpha = hoverIdx === -1 || isHi ? 0.92 : 0.28;
      ctx.fillStyle = C.source;
      ctx.beginPath(); ctx.arc(s0x, s0y, isHi ? 5.8 : 3.8, 0, Math.PI * 2); ctx.fill();
      ctx.fillStyle = C.target;
      ctx.beginPath(); ctx.arc(s1x, s1y, isHi ? 5.8 : 3.8, 0, Math.PI * 2); ctx.fill();
      ctx.restore();
    }
  }

  const loop = createLoopController(container, (dt) => {
    let dirty = false;

    // Smoothly morph blend -> mode
    const diff = mode - blend;
    if (Math.abs(diff) > 0.002) {
      const step = Math.sign(diff) * Math.min(Math.abs(diff), dt * 2.4);
      blend += step;
      dirty = true;
    } else if (blend !== mode) {
      blend = mode;
      dirty = true;
    }

    // Advance gliding beads & auto-cycle across stages when playing
    if (autoCycle) {
      pulseT = (pulseT + dt * 0.42) % 1;
      stageTimer += dt;
      const holdSec = mode === 2 ? 3.2 : 2.6;
      if (stageTimer >= holdSec && Math.abs(mode - blend) < 0.01) {
        setStage((mode + 1) % 3, false);
      }
      dirty = true;
    } else if (Math.abs(mode - blend) < 0.002) {
      // Morph finished in manual mode — pause rAF cleanly to save CPU
      loop.setPlaying(false);
    }

    if (dirty) render();
  });

  playBtn.addEventListener("click", () => {
    autoCycle = !autoCycle;
    playBtn.textContent = autoCycle ? "Pause" : "Play";
    if (autoCycle) {
      stageTimer = 0;
      loop.setPlaying(true);
    } else if (Math.abs(mode - blend) < 0.002) {
      loop.setPlaying(false);
    }
  });

  canvas.addEventListener("mousemove", (e) => {
    const [mx, my] = canvasPointerPos(canvas, e, W, H);
    let best = -1, bestD = 18;
    for (let i = 0; i < cData.source.length; i++) {
      const sPt = cData.source[i];
      const indT = cData.target[cData.independent_perm[i]];
      const endT = odeTrajs[i][odeTrajs[i].length - 1];
      const txEnd = blend <= 1 ? indT[0] * (1 - blend) + endT[0] * blend : endT[0];
      const tyEnd = blend <= 1 ? indT[1] * (1 - blend) + endT[1] * blend : endT[1];
      const [x0, y0] = mapFn(sPt[0], sPt[1], 0);
      const [x1, y1] = mapFn(txEnd, tyEnd, 1);
      const d = Math.min(Math.hypot(mx - x0, my - y0), Math.hypot(mx - x1, my - y1));
      if (d < bestD) { bestD = d; best = i; }
    }
    if (best !== hoverIdx) { hoverIdx = best; render(); }
  });
  canvas.addEventListener("mouseleave", () => { hoverIdx = -1; render(); });

  render();
  return () => loop.destroy();
}

// ---------- FIGURE 15: Side-by-Side Superimposed Straightness (FM vs RF) ----------
function mountFmVsRfTrajectories(container, data) {
  const C = getThemeColors(container);
  const { fm, rf } = data.models;
  const W = 860, H = 370;

  const { canvas, ctx, controls, badgeRefs } = createWidgetShell(container, {
    width: W, height: H,
    legend: [
      { label: "Target p₁", color: C.target },
      { label: "Flow Matching (curved)", color: C.fm, type: "line" },
      { label: "Rectified Flow (straight)", color: C.rf, type: "line" },
    ],
    badges: [
      { id: "fmStat", text: `FM arc/chord: ${data.meta.metrics.fm.straightness_ratio.toFixed(2)}×`, cls: "rf-pill-fm" },
      { id: "rfStat", text: `RF arc/chord: ${data.meta.metrics.rf.straightness_ratio.toFixed(2)}×`, cls: "rf-pill-rf" },
    ],
    controlsHtml: `
      <button class="rf-btn" data-action="play">Pause</button>
      <button class="rf-btn" data-action="reset">Reset</button>
      <span class="rf-hint">Tap anywhere in either panel to launch identical starting points in both models</span>
    `,
  });

  const mapL = makeCenteredMapper(W * 0.25, H * 0.52, 102);
  const mapR = makeCenteredMapper(W * 0.75, H * 0.52, 102);

  let pairs = data.vis.highlight_x0.map(([x, y]) => ({
    fm: integrateEuler(fm, x, y, 40),
    rf: integrateEuler(rf, x, y, 40),
  }));
  let t = 0.88;
  let hold = 0;
  const playBtn = controls.querySelector('[data-action="play"]');

  function drawSide(xStart, panelW, title, accent, mapFn, key) {
    drawSubtleGrid(ctx, xStart, 0, panelW, H, 36);
    drawPanelLabel(ctx, title, xStart + 18, 28, accent);

    drawDots(ctx, data.vis.target.slice(0, 300), mapFn, C.target, 2.3, 0.28);

    for (const pair of pairs) {
      const pts = pair[key];
      ctx.save();
      ctx.strokeStyle = accent;
      ctx.globalAlpha = 0.2;
      ctx.lineWidth = 1.6;
      ctx.beginPath();
      for (let k = 0; k < pts.length; k++) {
        const [sx, sy] = mapFn(pts[k][0], pts[k][1]);
        if (k === 0) ctx.moveTo(sx, sy); else ctx.lineTo(sx, sy);
      }
      ctx.stroke();

      const maxI = Math.floor(t * (pts.length - 1));
      ctx.globalAlpha = 0.92;
      ctx.lineWidth = 2.3;
      ctx.beginPath();
      for (let k = 0; k <= maxI; k++) {
        const [sx, sy] = mapFn(pts[k][0], pts[k][1]);
        if (k === 0) ctx.moveTo(sx, sy); else ctx.lineTo(sx, sy);
      }
      const [cx, cy] = sampleTrajectoryAt(pts, t);
      const [csx, csy] = mapFn(cx, cy);
      ctx.lineTo(csx, csy);
      ctx.stroke();

      ctx.fillStyle = accent;
      ctx.beginPath(); ctx.arc(csx, csy, 4.0, 0, Math.PI * 2); ctx.fill();
      ctx.strokeStyle = C.bg; ctx.lineWidth = 1.3; ctx.stroke();
      ctx.restore();
    }
  }

  function render() {
    ctx.clearRect(0, 0, W, H);
    ctx.fillStyle = C.bg;
    ctx.fillRect(0, 0, W, H);
    drawSide(0, W / 2, "Flow Matching (1-FM)", C.fm, mapL, "fm");
    drawSide(W / 2, W / 2, "Rectified Flow (Reflow)", C.rf, mapR, "rf");
    ctx.strokeStyle = C.border;
    ctx.lineWidth = 1.5;
    ctx.beginPath(); ctx.moveTo(W / 2, 0); ctx.lineTo(W / 2, H); ctx.stroke();
  }

  const loop = createLoopController(container, (dt) => {
    if (hold > 0) {
      hold -= dt;
      if (hold <= 0) t = 0;
    } else {
      t += dt * 0.32;
      if (t >= 1) { t = 1; hold = 1.2; }
    }
    render();
  });

  playBtn.addEventListener("click", () => {
    const p = !loop.isPlaying();
    loop.setPlaying(p);
    playBtn.textContent = p ? "Pause" : "Play";
  });
  controls.querySelector('[data-action="reset"]').addEventListener("click", () => {
    pairs = data.vis.highlight_x0.map(([x, y]) => ({
      fm: integrateEuler(fm, x, y, 40),
      rf: integrateEuler(rf, x, y, 40),
    }));
    t = 0; hold = 0; render();
  });
  canvas.addEventListener("click", (e) => {
    const [mx, my] = canvasPointerPos(canvas, e, W, H);
    const cx = mx > W / 2 ? W * 0.75 : W * 0.25;
    const x0 = Math.max(-1.6, Math.min(1.6, (mx - cx) / 102));
    const y0 = Math.max(-1.6, Math.min(1.6, (H * 0.52 - my) / 102));
    pairs.push({ fm: integrateEuler(fm, x0, y0, 40), rf: integrateEuler(rf, x0, y0, 40) });
    if (pairs.length > 20) pairs.shift();
    const rFM = trajectoryStraightness(pairs[pairs.length - 1].fm);
    const rRF = trajectoryStraightness(pairs[pairs.length - 1].rf);
    badgeRefs.fmStat.textContent = `Last FM: ${rFM.toFixed(2)}×`;
    badgeRefs.rfStat.textContent = `Last RF: ${rRF.toFixed(2)}×`;
    t = 0.05; hold = 0; render();
  });

  render();
  return () => loop.destroy();
}

// ---------- FIGURE 16: Live Euler Step Comparison (FM vs RF + MAWS Warm Start Toggle) ----------
function mountEulerStepComparison(container, data) {
  const C = getThemeColors(container);
  const { fm, rf } = data.models;
  const W = 860, H = 370;
  const stepOptions = [1, 2, 4, 8, 16, 32];
  let nSteps = 1;
  let warmStart = false; // false: Cold Start (t0 = 0), true: MAWS Warm Start (t0 = 0.60 > t_S)
  const tWarm = 0.60;

  const { ctx, controls, badgeRefs } = createWidgetShell(container, {
    width: W, height: H, staticCursor: true,
    legend: [
      { label: "Ground Truth Target p₁", color: C.target },
      { label: "Flow Matching Samples", color: C.fm },
      { label: "Rectified Flow Samples", color: C.rf },
    ],
    badges: [
      { id: "mode", text: "Cold Start (t₀ = 0.00)" },
      { id: "fmErr", text: "FM L2 err: --", cls: "rf-pill-fm" },
      { id: "rfErr", text: "RF L2 err: --", cls: "rf-pill-rf" },
    ],
    controlsHtml: `
      <span class="rf-slider-label">Euler Steps N:</span>
      <div class="rf-btn-group">
        ${stepOptions.map((n) => `<button class="rf-btn ${n === nSteps ? "active" : ""}" data-n="${n}">${n}</button>`).join("")}
      </div>
      <div class="rf-btn-group">
        <button class="rf-btn active" data-start="cold">Cold Start (t₀ = 0)</button>
        <button class="rf-btn" data-start="warm">Warm Start (t₀ = 0.60 > t_S)</button>
      </div>
      <span class="rf-hint">Toggle Warm Start (MAWS) to skip past speciation t_S ≈ 0.45</span>
    `,
  });

  const src = data.vis.source;
  const tgtPool = data.vis.target;

  // Deterministic pseudo-random shifted prior chunks (mimicking MAWS shifting a previous action chunk)
  const warmInit = src.map(([sx, sy], i) => {
    const tgt = tgtPool[i % tgtPool.length];
    const ang = (i * 2.399963) % (Math.PI * 2);
    const rad = 0.14 * (0.45 + 0.55 * ((i * 73) % 100) / 100);
    const xPrior = tgt[0] + Math.cos(ang) * rad;
    const yPrior = tgt[1] + Math.sin(ang) * rad;
    // Marginal-aligned re-noising: x_{t0} = (1 - t0) * eps + t0 * x_prior
    return [
      (1 - tWarm) * sx + tWarm * xPrior,
      (1 - tWarm) * sy + tWarm * yPrior,
    ];
  });

  function integrateFrom(model, x0, y0, tStart, steps) {
    let x = x0;
    let y = y0;
    const dt = (1 - tStart) / steps;
    for (let k = 0; k < steps; k++) {
      const [vx, vy] = evalVelocity(model, x, y, tStart + k * dt);
      x += dt * vx;
      y += dt * vy;
    }
    return [x, y];
  }

  // Exact 32-step reference endpoints for both Cold and Warm starts
  const fmRefCold = src.map(([x, y]) => integrateFrom(fm, x, y, 0, 32));
  const rfRefCold = src.map(([x, y]) => integrateFrom(rf, x, y, 0, 32));
  const fmRefWarm = warmInit.map(([x, y]) => integrateFrom(fm, x, y, tWarm, 32));
  const rfRefWarm = warmInit.map(([x, y]) => integrateFrom(rf, x, y, tWarm, 32));

  const mapL = makeCenteredMapper(W * 0.25, H * 0.53, 102);
  const mapR = makeCenteredMapper(W * 0.75, H * 0.53, 102);

  function render() {
    ctx.clearRect(0, 0, W, H);
    ctx.fillStyle = C.bg;
    ctx.fillRect(0, 0, W, H);

    drawSubtleGrid(ctx, 0, 0, W / 2, H, 36);
    drawSubtleGrid(ctx, W / 2, 0, W / 2, H, 36);

    const tag = warmStart ? `Warm t₀=${tWarm.toFixed(2)}, ${nSteps} step${nSteps > 1 ? "s" : ""}` : `${nSteps} Euler step${nSteps > 1 ? "s" : ""}`;
    drawPanelLabel(ctx, `Flow Matching (${tag})`, 18, 28, C.fm);
    drawPanelLabel(ctx, `Rectified Flow (${tag})`, W / 2 + 18, 28, C.rf);

    drawDots(ctx, data.vis.target.slice(0, 320), mapL, C.target, 2.2, 0.2);
    drawDots(ctx, data.vis.target.slice(0, 320), mapR, C.target, 2.2, 0.2);

    const starts = warmStart ? warmInit : src;
    const t0 = warmStart ? tWarm : 0;
    const fmRef = warmStart ? fmRefWarm : fmRefCold;
    const rfRef = warmStart ? rfRefWarm : rfRefCold;

    if (warmStart) {
      // Show faint marginal-aligned warm start cloud x_{t0}
      drawDots(ctx, starts.slice(0, 140), mapL, C.source, 1.8, 0.16);
      drawDots(ctx, starts.slice(0, 140), mapR, C.source, 1.8, 0.16);
    }

    const fmOut = starts.map(([x, y]) => integrateFrom(fm, x, y, t0, nSteps));
    const rfOut = starts.map(([x, y]) => integrateFrom(rf, x, y, t0, nSteps));

    drawDots(ctx, fmOut, mapL, C.fm, 3.0, 0.85);
    drawDots(ctx, rfOut, mapR, C.rf, 3.0, 0.85);

    let errFM = 0, errRF = 0;
    for (let i = 0; i < starts.length; i++) {
      errFM += Math.hypot(fmOut[i][0] - fmRef[i][0], fmOut[i][1] - fmRef[i][1]);
      errRF += Math.hypot(rfOut[i][0] - rfRef[i][0], rfOut[i][1] - rfRef[i][1]);
    }
    errFM /= starts.length;
    errRF /= starts.length;

    badgeRefs.mode.textContent = warmStart ? `Warm Start (t₀ = ${tWarm.toFixed(2)} > t_S)` : "Cold Start (t₀ = 0.00)";
    badgeRefs.fmErr.textContent = `FM L2 err: ${errFM.toFixed(3)}`;
    badgeRefs.rfErr.textContent = `RF L2 err: ${errRF.toFixed(3)}`;

    ctx.strokeStyle = C.border;
    ctx.lineWidth = 1.5;
    ctx.beginPath(); ctx.moveTo(W / 2, 0); ctx.lineTo(W / 2, H); ctx.stroke();
  }

  const stepBtns = Array.from(controls.querySelectorAll("[data-n]"));
  stepBtns.forEach((btn) => {
    btn.addEventListener("click", () => {
      nSteps = parseInt(btn.dataset.n, 10);
      stepBtns.forEach((b) => b.classList.toggle("active", b === btn));
      render();
    });
  });

  const startBtns = Array.from(controls.querySelectorAll("[data-start]"));
  startBtns.forEach((btn) => {
    btn.addEventListener("click", () => {
      warmStart = btn.dataset.start === "warm";
      startBtns.forEach((b) => b.classList.toggle("active", b === btn));
      render();
    });
  });

  render();
  return () => {};
}

// ---------- FIGURE 17: Animated Time-Varying Vector Fields (FM vs RF + Speciation Window) ----------
function mountVectorFieldComparison(container, data) {
  const C = getThemeColors(container);
  const { fm, rf } = data.models;
  const W = 860, H = 405;
  const TS_LO = 0.38;
  const TS_MID = 0.45;
  const TS_HI = 0.54;

  const { ctx, controls, badgeRefs } = createWidgetShell(container, {
    width: W, height: H, staticCursor: true,
    legend: [
      { label: "Target p₁", color: C.target },
      { label: "v_FM(x, t) (speciation flip)", color: C.fm, type: "line" },
      { label: "v_RF(x, t) (steady field)", color: C.rf, type: "line" },
    ],
    badges: [
      { id: "time", text: "t = 0.45" },
      { id: "regime", text: "Speciation Window (t ≈ t_S)", cls: "rf-pill-fm" },
    ],
    controlsHtml: `
      <button class="rf-btn" data-action="play">Pause</button>
      <div class="rf-slider-wrap">
        <span class="rf-slider-label" data-role="tlabel">t = 0.45</span>
        <input class="rf-slider" type="range" min="0" max="1" step="0.005" value="0.45" data-role="slider" />
      </div>
      <button class="rf-btn" data-action="jump-ts">Jump to t_S (0.45)</button>
      <span class="rf-hint">FM field pivots sharply through speciation t_S ≈ 0.45; RF stays calm</span>
    `,
  });

  const mapL = makeCenteredMapper(W * 0.25, H * 0.48, 96);
  const mapR = makeCenteredMapper(W * 0.75, H * 0.48, 96);
  let t = TS_MID;

  const gridN = 11;
  const gridPts = [];
  for (let ix = 0; ix < gridN; ix++) {
    for (let iy = 0; iy < gridN; iy++) {
      gridPts.push([-1.45 + (2.9 * ix) / (gridN - 1), -1.45 + (2.9 * iy) / (gridN - 1)]);
    }
  }

  const slider = controls.querySelector('[data-role="slider"]');
  const tlabel = controls.querySelector('[data-role="tlabel"]');
  const playBtn = controls.querySelector('[data-action="play"]');

  function drawField(xStart, panelW, title, accent, model, mapFn, highlightSpeciation) {
    drawSubtleGrid(ctx, xStart, 0, panelW, H - 46, 36);

    if (highlightSpeciation) {
      ctx.save();
      ctx.fillStyle = "rgba(234, 88, 12, 0.055)";
      ctx.fillRect(xStart, 0, panelW, H - 46);
      ctx.restore();
    }

    drawPanelLabel(ctx, title, xStart + 18, 26, accent);
    drawDots(ctx, data.vis.target.slice(0, 260), mapFn, C.target, 2.0, 0.18);

    for (let i = 0; i < gridPts.length; i++) {
      const [gx, gy] = gridPts[i];
      const [vx, vy] = evalVelocity(model, gx, gy, t);
      const mag = Math.hypot(vx, vy);
      if (mag < 1e-3) continue;
      const clampedMag = Math.min(mag, 1.8);
      const scale = 0.142 * (clampedMag / mag);
      const [sx, sy] = mapFn(gx, gy);
      const [ex, ey] = mapFn(gx + vx * scale, gy + vy * scale);
      drawArrow(ctx, sx, sy, ex, ey, accent, 1.65, 5.5);
    }
  }

  function drawRegimeTimeline() {
    const barY = H - 30;
    const barX = 48;
    const barW = W - 96;
    const barH = 10;

    // Divider above timeline
    ctx.save();
    ctx.strokeStyle = C.border;
    ctx.lineWidth = 1;
    ctx.beginPath(); ctx.moveTo(0, H - 46); ctx.lineTo(W, H - 46); ctx.stroke();

    // Base track
    ctx.fillStyle = C.surface;
    ctx.strokeStyle = C.border;
    ctx.beginPath();
    ctx.roundRect(barX, barY, barW, barH, 5);
    ctx.fill();
    ctx.stroke();

    // Speciation transition band (t in [0.38, 0.54])
    const sx1 = barX + TS_LO * barW;
    const sw = (TS_HI - TS_LO) * barW;
    ctx.fillStyle = "rgba(234, 88, 12, 0.28)";
    ctx.fillRect(sx1, barY, sw, barH);

    // Center t_S tick
    const sMid = barX + TS_MID * barW;
    ctx.strokeStyle = C.fm;
    ctx.lineWidth = 1.6;
    ctx.beginPath(); ctx.moveTo(sMid, barY - 3); ctx.lineTo(sMid, barY + barH + 3); ctx.stroke();

    // Regime labels
    drawSmallTag(ctx, "Mean-Pinch (t < t_S)", barX + 0.18 * barW, barY - 6, C.muted);
    drawSmallTag(ctx, "Speciation t_S ≈ 0.45", sMid, barY - 6, C.fm);
    drawSmallTag(ctx, "Mode Commitment (t > t_S · MAWS zone)", barX + 0.77 * barW, barY - 6, C.rf);

    // Current t cursor
    const cx = barX + t * barW;
    ctx.fillStyle = C.text;
    ctx.beginPath(); ctx.arc(cx, barY + barH / 2, 5.5, 0, Math.PI * 2); ctx.fill();
    ctx.strokeStyle = C.bg; ctx.lineWidth = 1.8; ctx.stroke();
    ctx.restore();
  }

  function render() {
    ctx.clearRect(0, 0, W, H);
    ctx.fillStyle = C.bg;
    ctx.fillRect(0, 0, W, H);

    const inSpeciation = t >= TS_LO && t <= TS_HI;
    drawField(0, W / 2, "Flow Matching Vector Field v_FM(x, t)", C.fm, fm, mapL, inSpeciation);
    drawField(W / 2, W / 2, "Rectified Flow Vector Field v_RF(x, t)", C.rf, rf, mapR, false);

    ctx.strokeStyle = C.border;
    ctx.lineWidth = 1.5;
    ctx.beginPath(); ctx.moveTo(W / 2, 0); ctx.lineTo(W / 2, H - 46); ctx.stroke();

    drawRegimeTimeline();

    slider.value = t.toFixed(3);
    tlabel.textContent = `t = ${t.toFixed(2)}`;
    badgeRefs.time.textContent = `t = ${t.toFixed(2)}`;
    if (t < TS_LO) {
      badgeRefs.regime.textContent = "Regime: Inward Mean-Pinch (t < t_S)";
      badgeRefs.regime.className = "rf-pill";
    } else if (inSpeciation) {
      badgeRefs.regime.textContent = "Regime: Speciation Bifurcation (t ≈ t_S)";
      badgeRefs.regime.className = "rf-pill rf-pill-fm";
    } else {
      badgeRefs.regime.textContent = "Regime: Mode Commitment (t > t_S)";
      badgeRefs.regime.className = "rf-pill rf-pill-rf";
    }
  }

  const loop = createLoopController(container, (dt) => {
    t = (t + dt * 0.22) % 1;
    render();
  });

  playBtn.addEventListener("click", () => {
    const p = !loop.isPlaying();
    loop.setPlaying(p);
    playBtn.textContent = p ? "Pause" : "Play";
  });
  slider.addEventListener("input", () => {
    loop.setPlaying(false);
    playBtn.textContent = "Play";
    t = parseFloat(slider.value);
    render();
  });
  controls.querySelector('[data-action="jump-ts"]').addEventListener("click", () => {
    loop.setPlaying(false);
    playBtn.textContent = "Play";
    t = TS_MID;
    render();
  });

  render();
  return () => loop.destroy();
}

// ---------- FIGURE 18: 2D Robotics Obstacle Bifurcation (Exact Bimodal Flow Model) ----------
function mountObstacleBifurcation(container) {
  const C = getThemeColors(container);
  const W = 840, H = 365;

  const { canvas, ctx, controls, badgeRefs } = createWidgetShell(container, {
    width: W, height: H,
    legend: [
      { label: "Expert Action Corridors p₁(a | obs)", color: C.target },
      { label: "Collision-Free Rollouts", color: C.rf, type: "line" },
      { label: "Colliding Rollouts", color: C.error, type: "line" },
      { label: "Obstacle", color: "#64748b" },
    ],
    badges: [
      { id: "nfe", text: "1 NFE" },
      { id: "coll", text: "Collisions: 100%", cls: "rf-pill-fm" },
    ],
    controlsHtml: `
      <div class="rf-btn-group">
        <button class="rf-btn" data-policy="mse">MSE Regression</button>
        <button class="rf-btn active" data-policy="fm1">1-Step 1-FM</button>
        <button class="rf-btn" data-policy="rf1">Rectified Flow (1-Step)</button>
        <button class="rf-btn" data-policy="maws">MAWS Warm Start (1-Step)</button>
      </div>
      <div class="rf-btn-group">
        <button class="rf-btn active" data-scene="bimodal">Obstacle (Bimodal)</button>
        <button class="rf-btn" data-scene="unimodal">Open Space (Unimodal)</button>
      </div>
      <button class="rf-btn" data-action="resample">Resample</button>
      <span class="rf-hint">Compare 1-step policies across bimodal obstacle clutter vs. unimodal open space</span>
    `,
  });

  // Exact closed-form 1D clearance-height Gaussian Mixture Flow Matching
  const SIG0 = 0.65;
  const SIG1 = 0.075;
  const OBS_R = 0.34;
  let obsY = 0.0;
  let policy = "fm1";      // "mse" | "fm1" | "rf1" | "maws"
  let scene = "bimodal";   // "bimodal" | "unimodal"
  let animProg = 0.85;
  let hold = 0;

  // 18 deterministic Gaussian noise draws (balanced positive/negative)
  let epsDraws = [];
  function regenerateDraws() {
    epsDraws = [];
    for (let i = 0; i < 18; i++) {
      // Stratified quantiles + light jitter so both corridors are evenly populated
      const u = (i + 0.5) / 18;
      // Approximate inverse standard normal (Beasley-Springer-Moro-like simple logit approx scaled)
      const z = Math.log(u / (1 - u)) * 0.58 + (Math.random() - 0.5) * 0.22;
      epsDraws.push(z * SIG0);
    }
  }
  regenerateDraws();

  function getModes() {
    if (scene === "unimodal") return [{ mu: 0.0, w: 1.0 }];
    const muUp = Math.max(0.72, obsY + OBS_R + 0.26);
    const muDn = Math.min(-0.72, obsY - OBS_R - 0.26);
    return [{ mu: muUp, w: 0.5 }, { mu: muDn, w: 0.5 }];
  }

  // Exact Bayes-optimal 1-FM marginal velocity v*(a_t, t) for 1D Gaussian mixture
  function exactFMVelocity(at, t, modes) {
    const tc = Math.min(0.999, Math.max(0.0, t));
    const om = 1 - tc;
    const varT = om * om * SIG0 * SIG0 + tc * tc * SIG1 * SIG1;
    let maxLogW = -Infinity;
    const logWs = modes.map((m) => {
      const lw = Math.log(m.w) - ((at - tc * m.mu) ** 2) / (2 * varT);
      if (lw > maxLogW) maxLogW = lw;
      return lw;
    });
    let sumW = 0;
    const ws = logWs.map((lw) => {
      const val = Math.exp(lw - maxLogW);
      sumW += val;
      return val;
    });

    let eA1 = 0;
    for (let k = 0; k < modes.length; k++) {
      const rk = ws[k] / sumW;
      const postMean = (tc * SIG1 * SIG1 * at + om * om * SIG0 * SIG0 * modes[k].mu) / varT;
      eA1 += rk * postMean;
    }
    return (eA1 - at) / Math.max(1e-3, om);
  }

  function integrateExact1FM(a0, tStart, steps, modes) {
    let a = a0;
    const dt = (1 - tStart) / steps;
    for (let k = 0; k < steps; k++) {
      a += dt * exactFMVelocity(a, tStart + k * dt, modes);
    }
    return a;
  }

  function computePredictedClearances() {
    const modes = getModes();
    const meanMu = modes.reduce((acc, m) => acc + m.w * m.mu, 0);

    if (policy === "mse") {
      // Deterministic L2 regression predicts the conditional mean E[a | obs]
      return epsDraws.map(() => meanMu);
    }
    if (policy === "fm1") {
      // 1 Euler step of 1-FM from t0 = 0
      return epsDraws.map((e) => e + 1.0 * exactFMVelocity(e, 0.0, modes));
    }
    if (policy === "rf1") {
      // Exact 1D Rectified Flow (2-RF): straight chord from e -> Phi_1^{1-FM}(e), exact in 1 Euler step!
      return epsDraws.map((e) => integrateExact1FM(e, 0.0, 40, modes));
    }
    // MAWS Warm Start: previous chunk committed to upper corridor (or 0 in open space),
    // re-noised to exact marginal at t0 = 0.72 > t_S, then 1 Euler step of 1-FM!
    const t0 = 0.72;
    const prevBase = modes[0].mu;
    return epsDraws.map((e, idx) => {
      const shiftedPrior = prevBase + (((idx % 5) - 2) * 0.035);
      const aT0 = (1 - t0) * e + t0 * shiftedPrior;
      return aT0 + (1 - t0) * exactFMVelocity(aT0, t0, modes);
    });
  }

  // Map workspace coordinates x in [-1.5, 1.5], y in [-1.15, 1.15] -> screen
  const scale = 132;
  const cx = W * 0.5, cy = H * 0.52;
  const toScreen = (x, y) => [cx + x * scale, cy - y * scale];

  function pathPoint(s, clearance) {
    const x = -1.18 + 2.36 * s;
    const arch = Math.sin(Math.PI * s);
    const y = clearance * arch * arch;
    return [x, y];
  }

  function hitsObstacle(clearance) {
    if (scene === "unimodal") return false;
    for (let k = 0; k <= 40; k++) {
      const [px, py] = pathPoint(k / 40, clearance);
      if (Math.hypot(px - 0.0, py - obsY) < OBS_R + 0.035) return true;
    }
    return false;
  }

  function render() {
    ctx.clearRect(0, 0, W, H);
    ctx.fillStyle = C.bg;
    ctx.fillRect(0, 0, W, H);
    drawSubtleGrid(ctx, 0, 0, W, H, 36);

    const modes = getModes();
    const titles = {
      mse: "MSE Regression — Averages Bimodal Demonstrations Straight Into the Obstacle",
      fm1: scene === "bimodal"
        ? "1-Step Flow Matching (Cold Start t₀=0) — Mean-Pinch Collides With Obstacle"
        : "1-Step Flow Matching (Open Space) — Unimodal Target Succeeds in 1 Step!",
      rf1: "Rectified Flow (1-Step Euler) — Straight Non-Crossing Paths Commit Cleanly",
      maws: "MAWS Warm Start (t₀=0.72 > t_S, 1-Step 1-FM) — Skips Past Speciation Safely",
    };

    // Faint expert corridor ribbons
    for (const m of modes) {
      ctx.save();
      ctx.strokeStyle = "rgba(37, 99, 235, 0.14)";
      ctx.lineWidth = 22;
      ctx.lineCap = "round";
      ctx.beginPath();
      for (let k = 0; k <= 40; k++) {
        const [px, py] = pathPoint(k / 40, m.mu);
        const [sx, sy] = toScreen(px, py);
        if (k === 0) ctx.moveTo(sx, sy); else ctx.lineTo(sx, sy);
      }
      ctx.stroke();
      ctx.restore();
    }

    // Subtle 2-link robot arm silhouette on far left reaching Start
    const [baseX, baseY] = toScreen(-1.72, -0.58);
    const [elbowX, elbowY] = toScreen(-1.46, 0.14);
    const [startX, startY] = toScreen(-1.18, 0.0);
    const [goalX, goalY] = toScreen(1.18, 0.0);

    ctx.save();
    ctx.strokeStyle = C.border;
    ctx.lineWidth = 7;
    ctx.lineCap = "round";
    ctx.lineJoin = "round";
    ctx.beginPath();
    ctx.moveTo(baseX, baseY);
    ctx.lineTo(elbowX, elbowY);
    ctx.lineTo(startX, startY);
    ctx.stroke();
    ctx.fillStyle = C.muted;
    ctx.beginPath(); ctx.arc(elbowX, elbowY, 5, 0, Math.PI * 2); ctx.fill();
    ctx.restore();

    // Central obstacle (when bimodal)
    if (scene === "bimodal") {
      const [ox, oy] = toScreen(0.0, obsY);
      const rPx = OBS_R * scale;
      ctx.save();
      ctx.fillStyle = "rgba(100, 116, 139, 0.16)";
      ctx.strokeStyle = "#64748b";
      ctx.lineWidth = 2.2;
      ctx.beginPath(); ctx.arc(ox, oy, rPx, 0, Math.PI * 2); ctx.fill(); ctx.stroke();

      // Subtle diagonal hatch inside obstacle
      ctx.clip();
      ctx.strokeStyle = "rgba(100, 116, 139, 0.24)";
      ctx.lineWidth = 1.2;
      for (let d = -rPx * 2; d <= rPx * 2; d += 11) {
        ctx.beginPath();
        ctx.moveTo(ox + d - rPx, oy - rPx);
        ctx.lineTo(ox + d + rPx, oy + rPx);
        ctx.stroke();
      }
      ctx.restore();
      drawSmallTag(ctx, "Obstacle", ox, oy + 4, C.text);
    }

    // Draw sampled trajectories up to animProg
    const clearances = computePredictedClearances();
    let nColl = 0;
    const stepsDraw = 44;
    const maxK = Math.max(1, Math.floor(animProg * stepsDraw));

    for (let i = 0; i < clearances.length; i++) {
      const cl = clearances[i];
      const coll = hitsObstacle(cl);
      if (coll) nColl++;
      const col = coll ? C.error : C.rf;

      ctx.save();
      // Faint full predicted path preview so switching modes shows complete corridors immediately
      if (policy !== "mse" || i === 0) {
        ctx.strokeStyle = col;
        ctx.lineWidth = 1.4;
        ctx.globalAlpha = 0.24;
        ctx.beginPath();
        for (let k = 0; k <= stepsDraw; k++) {
          const [px, py] = pathPoint(k / stepsDraw, cl);
          const [sx, sy] = toScreen(px, py);
          if (k === 0) ctx.moveTo(sx, sy); else ctx.lineTo(sx, sy);
          if (coll && scene === "bimodal" && Math.hypot(px, py - obsY) < OBS_R) break;
        }
        ctx.stroke();
      }

      ctx.strokeStyle = col;
      ctx.lineWidth = policy === "mse" ? 3.2 : 2.1;
      ctx.globalAlpha = policy === "mse" ? (i === 0 ? 0.95 : 0.0) : (coll ? 0.78 : 0.74);
      ctx.beginPath();
      let stoppedAtImpact = false;
      let tipX = startX, tipY = startY;

      for (let k = 0; k <= maxK; k++) {
        const s = k / stepsDraw;
        const [px, py] = pathPoint(s, cl);
        const [sx, sy] = toScreen(px, py);
        if (k === 0) ctx.moveTo(sx, sy); else ctx.lineTo(sx, sy);
        tipX = sx; tipY = sy;
        if (coll && scene === "bimodal" && Math.hypot(px, py - obsY) < OBS_R) {
          stoppedAtImpact = true;
          break;
        }
      }
      ctx.stroke();

      // Moving end-effector dot or impact burst
      if (policy !== "mse" || i === 0) {
        ctx.globalAlpha = 0.95;
        ctx.fillStyle = col;
        ctx.beginPath(); ctx.arc(tipX, tipY, stoppedAtImpact ? 5.2 : 3.4, 0, Math.PI * 2); ctx.fill();
        if (stoppedAtImpact) {
          ctx.strokeStyle = C.error;
          ctx.lineWidth = 1.6;
          ctx.beginPath(); ctx.arc(tipX, tipY, 10, 0, Math.PI * 2); ctx.stroke();
        }
      }
      ctx.restore();
    }

    // Start & Goal markers
    ctx.fillStyle = C.source;
    ctx.beginPath(); ctx.arc(startX, startY, 7.5, 0, Math.PI * 2); ctx.fill();
    ctx.strokeStyle = C.bg; ctx.lineWidth = 2; ctx.stroke();
    drawSmallTag(ctx, "Start (q₀)", startX, startY + 24, C.source);

    ctx.fillStyle = C.target;
    ctx.beginPath(); ctx.arc(goalX, goalY, 8.5, 0, Math.PI * 2); ctx.fill();
    ctx.strokeStyle = C.bg; ctx.lineWidth = 2; ctx.stroke();
    drawSmallTag(ctx, "Goal Pose", goalX, goalY + 24, C.target);

    const collPct = Math.round((100 * nColl) / clearances.length);
    const titleCol = collPct > 0 ? C.error : C.rf;
    drawPanelLabel(ctx, titles[policy], 18, 26, titleCol);

    badgeRefs.nfe.textContent = policy === "mse" ? "1 Forward Pass (MSE)" : "1 Euler Step (1 NFE)";
    badgeRefs.coll.textContent = collPct === 0 ? "Collisions: 0% (Safe)" : `Collisions: ${collPct}%`;
    badgeRefs.coll.className = `rf-pill ${collPct === 0 ? "rf-pill-rf" : "rf-pill-fm"}`;
  }

  const loop = createLoopController(container, (dt) => {
    if (hold > 0) {
      hold -= dt;
      if (hold <= 0) animProg = 0.02;
    } else {
      animProg += dt * 0.48;
      if (animProg >= 1) { animProg = 1; hold = 1.2; }
    }
    render();
  });

  const polBtns = Array.from(controls.querySelectorAll("[data-policy]"));
  polBtns.forEach((btn) => {
    btn.addEventListener("click", () => {
      policy = btn.dataset.policy;
      polBtns.forEach((b) => b.classList.toggle("active", b === btn));
      animProg = 0.04;
      hold = 0;
      loop.wake();
      render();
    });
  });

  const scBtns = Array.from(controls.querySelectorAll("[data-scene]"));
  scBtns.forEach((btn) => {
    btn.addEventListener("click", () => {
      scene = btn.dataset.scene;
      scBtns.forEach((b) => b.classList.toggle("active", b === btn));
      animProg = 0.04;
      hold = 0;
      loop.wake();
      render();
    });
  });

  controls.querySelector('[data-action="resample"]').addEventListener("click", () => {
    regenerateDraws();
    animProg = 0.04;
    hold = 0;
    loop.wake();
    render();
  });

  // Allow clicking vertically near center to shift obstacle height slightly
  canvas.addEventListener("click", (e) => {
    if (scene !== "bimodal") return;
    const [mx, my] = canvasPointerPos(canvas, e, W, H);
    if (Math.abs(mx - cx) < 110) {
      obsY = Math.max(-0.28, Math.min(0.28, (cy - my) / scale));
      animProg = 0.04;
      hold = 0;
      loop.wake();
      render();
    }
  });

  render();
  return () => loop.destroy();
}

/* ==========================================================================
   5. Registry, Data Loader & AHA / Quarto Lifecycle Hooks
   ========================================================================== */

const WIDGET_REGISTRY = {
  "hero-comparison": mountHeroComparison,
  "fm-curved-flow": mountFmCurvedFlow,
  "probability-path": mountProbabilityPath,
  "single-trajectory": mountSingleTrajectory,
  "euler-integration": mountEulerIntegration,
  "linear-interpolation": mountLinearInterpolation,
  "conditional-field": mountConditionalField,
  "cfm-objective": mountCfmObjective,
  "superimposed-curvature": mountSuperimposedCurvature,
  "curvature-vs-euler": mountCurvatureVsEuler,
  "independent-coupling": (el, d) => mountCouplingWidget(el, d, "independent"),
  "ot-coupling": (el, d) => mountCouplingWidget(el, d, "ot"),
  "crossing-paths": mountCrossingPaths,
  "induced-coupling": mountInducedCoupling,
  "fm-vs-rf-trajectories": mountFmVsRfTrajectories,
  "euler-step-comparison": mountEulerStepComparison,
  "vector-field-comparison": mountVectorFieldComparison,
  "obstacle-bifurcation": mountObstacleBifurcation,
};

const DEFAULT_DATA_URL = new URL("./rf_data.json", import.meta.url).href;

async function loadData(url) {
  const resolvedUrl = url || DEFAULT_DATA_URL;
  if (!DATA_CACHE.has(resolvedUrl)) {
    DATA_CACHE.set(
      resolvedUrl,
      fetch(resolvedUrl).then((res) => {
        if (!res.ok) throw new Error(`Failed to fetch ${resolvedUrl}: ${res.status}`);
        return res.json();
      })
    );
  }
  return DATA_CACHE.get(resolvedUrl);
}

async function mountSingleWidget(el) {
  if (ACTIVE_INSTANCES.has(el) || el.dataset.rfMounting === "1") return;
  const type = el.dataset.rfWidget;
  const mountFn = WIDGET_REGISTRY[type];
  if (!mountFn) return;

  el.dataset.rfMounting = "1";
  const dataUrl = el.dataset.rfSrc || window.RF_DATA_URL || "";
  el.innerHTML = `<div class="rf-card"><div class="rf-loading">Loading interactive visualization…</div></div>`;

  try {
    const data = await loadData(dataUrl);
    const destroy = mountFn(el, data) || (() => {});
    const handle = { el, destroy };
    ACTIVE_INSTANCES.set(el, handle);
    ALL_INSTANCES.add(handle);
  } catch (err) {
    el.innerHTML = `<div class="rf-card"><div class="rf-loading">Unable to load interactive visualization: ${err.message}</div></div>`;
  } finally {
    delete el.dataset.rfMounting;
  }
}

export async function initRectifiedFlowWidgets(root = document) {
  const nodes = Array.from(root.querySelectorAll("[data-rf-widget]"));
  if (!nodes.length) return;

  // Kick off shared data load immediately in the background
  const firstUrl = nodes[0].dataset.rfSrc || window.RF_DATA_URL || "";
  loadData(firstUrl).catch(() => {});

  if (typeof IntersectionObserver === "undefined") {
    for (const el of nodes) await mountSingleWidget(el);
    return;
  }

  const mountIO = new IntersectionObserver(
    (entries, observer) => {
      for (const entry of entries) {
        if (entry.isIntersecting) {
          observer.unobserve(entry.target);
          mountSingleWidget(entry.target);
        }
      }
    },
    { rootMargin: "450px 0px" }
  );

  const vh = window.innerHeight || 900;
  for (const el of nodes) {
    if (ACTIVE_INSTANCES.has(el)) continue;
    const rect = el.getBoundingClientRect();
    if (rect.top < vh + 450 && rect.bottom > -450) {
      mountSingleWidget(el);
    } else {
      el.innerHTML = `<div class="rf-card"><div class="rf-loading">Scroll to activate interactive figure…</div></div>`;
      mountIO.observe(el);
    }
  }
}

export function destroyRectifiedFlowWidgets(root = document) {
  for (const handle of Array.from(ALL_INSTANCES)) {
    if (root === document || root.contains(handle.el)) {
      handle.destroy();
      ACTIVE_INSTANCES.delete(handle.el);
      ALL_INSTANCES.delete(handle);
    }
  }
}

// Expose global API for Astro / Alpine.js / HTMX consumers
if (typeof window !== "undefined") {
  window.TarfyRectifiedFlow = {
    init: initRectifiedFlowWidgets,
    destroy: destroyRectifiedFlowWidgets,
  };

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", () => initRectifiedFlowWidgets(document));
  } else {
    initRectifiedFlowWidgets(document);
  }

  // Re-render mounted canvases when host theme changes (light <-> dark)
  if (typeof MutationObserver !== "undefined" && document.documentElement) {
    const getThemeKey = () => {
      const htmlTheme = document.documentElement.getAttribute("data-theme") || "";
      const htmlDark = document.documentElement.classList.contains("dark") ? "1" : "0";
      const bodyDark = document.body?.classList.contains("quarto-dark") ? "1" : "0";
      return `${htmlTheme}|${htmlDark}|${bodyDark}`;
    };
    let lastTheme = getThemeKey();
    const themeObserver = new MutationObserver(() => {
      const nextTheme = getThemeKey();
      if (nextTheme === lastTheme) return;
      lastTheme = nextTheme;
      const mountedEls = Array.from(ALL_INSTANCES, (handle) => handle.el);
      if (!mountedEls.length) return;
      destroyRectifiedFlowWidgets(document);
      for (const el of mountedEls) {
        mountSingleWidget(el);
      }
    });
    themeObserver.observe(document.documentElement, {
      attributes: true,
      attributeFilter: ["data-theme", "class"],
    });
    if (document.body) {
      themeObserver.observe(document.body, {
        attributes: true,
        attributeFilter: ["class"],
      });
    } else {
      document.addEventListener("DOMContentLoaded", () => {
        if (document.body) {
          lastTheme = getThemeKey();
          themeObserver.observe(document.body, {
            attributes: true,
            attributeFilter: ["class"],
          });
        }
      });
    }
  }

  // Astro View Transitions & HTMX (2 & 4) lifecycle support
  document.addEventListener("astro:page-load", () => initRectifiedFlowWidgets(document));
  document.addEventListener("astro:before-swap", () => destroyRectifiedFlowWidgets(document));
  document.addEventListener("htmx:afterSwap", (e) => initRectifiedFlowWidgets(e.target || document));
  document.addEventListener("htmx:after:swap", (e) => initRectifiedFlowWidgets(e.target || document));
  document.addEventListener("htmx:beforeCleanupElement", (e) => destroyRectifiedFlowWidgets(e.target || document));
  document.addEventListener("htmx:before:cleanup", (e) => destroyRectifiedFlowWidgets(e.target || document));
}
