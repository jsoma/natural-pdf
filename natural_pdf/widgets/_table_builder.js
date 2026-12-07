// Natural PDF Interactive Table Builder (Milestone 1)
// Pure ESM + browser DOM/SVG anywidget frontend (zero external dependencies).

const SVG_NS = "http://www.w3.org/2000/svg";
const MIN_LINE_SPACING = 0.5;
const MAX_UNDO_DEPTH = 100;

function r1(n) {
  return Math.round(n * 10) / 10;
}

function clamp(v, lo, hi) {
  return Math.max(lo, Math.min(hi, v));
}

function normalizeBounds(raw) {
  if (raw && typeof raw === "object") {
    const x0 = Number(raw.x0);
    const top = Number(raw.top);
    const x1 = Number(raw.x1);
    const bottom = Number(raw.bottom);
    if (
      Number.isFinite(x0) &&
      Number.isFinite(top) &&
      Number.isFinite(x1) &&
      Number.isFinite(bottom) &&
      x1 > x0 &&
      bottom > top
    ) {
      return { x0, top, x1, bottom };
    }
  }
  return { x0: 0, top: 0, x1: 612, bottom: 792 };
}

function toNumArray(raw) {
  if (!Array.isArray(raw)) return [];
  const out = [];
  for (let i = 0; i < raw.length; i++) {
    const n = Number(raw[i]);
    if (Number.isFinite(n)) out.push(n);
  }
  return out;
}

function normalizeLines(arr, minVal, maxVal) {
  const sorted = toNumArray(arr)
    .map((v) => r1(clamp(v, minVal, maxVal)))
    .sort((a, b) => a - b);
  const out = [];
  for (let i = 0; i < sorted.length; i++) {
    const v = sorted[i];
    if (out.length === 0 || v - out[out.length - 1] >= MIN_LINE_SPACING) {
      out.push(v);
    }
  }
  return out;
}

function arraysEqual(a, b) {
  if (a.length !== b.length) return false;
  for (let i = 0; i < a.length; i++) {
    if (a[i] !== b[i]) return false;
  }
  return true;
}

function countWordsCrossed(x, words, horizontals) {
  if (!Array.isArray(words) || words.length === 0) return 0;
  const useYBand = Array.isArray(horizontals) && horizontals.length >= 2;
  const yMin = useYBand ? horizontals[0] : -Infinity;
  const yMax = useYBand ? horizontals[horizontals.length - 1] : Infinity;
  let count = 0;
  for (let i = 0; i < words.length; i++) {
    const w = words[i];
    if (!w) continue;
    if (useYBand && (w.bottom <= yMin || w.top >= yMax)) continue;
    const width = w.x1 - w.x0;
    if (width <= 0) continue;
    const pad = Math.min(0.5, width * 0.25);
    if (w.x0 + pad < x && x < w.x1 - pad) {
      count += 1;
    }
  }
  return count;
}

function isEditableTarget(target) {
  if (!target || typeof target !== "object") return false;
  const tag = target.tagName ? String(target.tagName).toUpperCase() : "";
  if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT") {
    return true;
  }
  if (target.isContentEditable) return true;
  if (typeof target.closest === "function" && target.closest("[contenteditable='true']")) {
    return true;
  }
  return false;
}

function svgEl(tag, attrs) {
  const node = document.createElementNS(SVG_NS, tag);
  if (attrs) {
    for (const [k, v] of Object.entries(attrs)) {
      if (v !== undefined && v !== null) {
        node.setAttribute(k, String(v));
      }
    }
  }
  return node;
}

function htmlEl(tag, attrs, ...children) {
  const node = document.createElement(tag);
  if (attrs) {
    for (const [k, v] of Object.entries(attrs)) {
      if (v === undefined || v === null || v === false) continue;
      if (k === "className") {
        node.className = v;
      } else if (k === "textContent") {
        node.textContent = v;
      } else if (k === "checked") {
        node.checked = Boolean(v);
      } else if (k === "hidden") {
        node.hidden = Boolean(v);
      } else if (k === "disabled") {
        node.disabled = Boolean(v);
      } else {
        node.setAttribute(k, String(v));
      }
    }
  }
  for (const child of children) {
    if (child === null || child === undefined || child === false) continue;
    if (typeof child === "string") {
      node.appendChild(document.createTextNode(child));
    } else {
      node.appendChild(child);
    }
  }
  return node;
}

export default {
  render({ model, el }) {
    el.innerHTML = "";

    // ---------------- State ----------------
    let bounds = normalizeBounds(model.get("bounds"));
    let words = Array.isArray(model.get("words")) ? model.get("words") : [];
    let verticals = toNumArray(model.get("verticals"));
    let horizontals = toNumArray(model.get("horizontals"));
    let crossingCounts = toNumArray(model.get("crossing_counts"));

    let mode = "select"; // "select" | "addv" | "addh" | "pan"
    let showWords = true;
    let selected = null; // { axis: "v"|"h", index: number } | null
    const undoStack = [];
    const redoStack = [];

    let vx = bounds.x0;
    let vy = bounds.top;
    let scale = 1;
    let fitScale = 1;
    let hasFitted = false;
    let userTransformed = false;

    let spaceDown = false;
    let isHovered = false;
    let drag = null;
    let pendingAdd = null;
    let copyTimer = null;

    // ---------------- DOM Structure ----------------
    const root = htmlEl("div", { className: "npdf-tb", tabindex: "0" });

    // Toolbar
    const btnSelect = htmlEl(
      "button",
      {
        type: "button",
        className: "npdf-tb-btn is-active",
        "data-tb-mode": "select",
        title: "Select and drag guide lines (V)",
      },
      "Select ",
      htmlEl("span", { className: "npdf-tb-kbd", textContent: "(V)" })
    );
    const btnAddV = htmlEl(
      "button",
      {
        type: "button",
        className: "npdf-tb-btn",
        "data-tb-mode": "addv",
        title: "Click canvas to add vertical column divider (C)",
      },
      "+ Vertical ",
      htmlEl("span", { className: "npdf-tb-kbd", textContent: "(C)" })
    );
    const btnAddH = htmlEl(
      "button",
      {
        type: "button",
        className: "npdf-tb-btn",
        "data-tb-mode": "addh",
        title: "Click canvas to add horizontal row divider (R)",
      },
      "+ Horizontal ",
      htmlEl("span", { className: "npdf-tb-kbd", textContent: "(R)" })
    );
    const btnPan = htmlEl(
      "button",
      {
        type: "button",
        className: "npdf-tb-btn",
        "data-tb-mode": "pan",
        title: "Pan page view (H or hold Space)",
      },
      "Pan ",
      htmlEl("span", { className: "npdf-tb-kbd", textContent: "(H)" })
    );

    const btnUndo = htmlEl("button", {
      type: "button",
      className: "npdf-tb-btn",
      "data-tb-action": "undo",
      disabled: true,
      title: "Undo (Ctrl+Z)",
      textContent: "Undo",
    });
    const btnRedo = htmlEl("button", {
      type: "button",
      className: "npdf-tb-btn",
      "data-tb-action": "redo",
      disabled: true,
      title: "Redo (Ctrl+Y / Ctrl+Shift+Z)",
      textContent: "Redo",
    });
    const btnReset = htmlEl("button", {
      type: "button",
      className: "npdf-tb-btn",
      "data-tb-action": "reset",
      title: "Restore initial auto-proposed lines",
      textContent: "Reset",
    });

    const wordsCheckbox = htmlEl("input", {
      type: "checkbox",
      "data-tb-toggle": "words",
      checked: true,
    });
    const wordsLabel = htmlEl(
      "label",
      { className: "npdf-tb-check", title: "Toggle detected word bounding boxes" },
      wordsCheckbox,
      "Words"
    );

    const btnZoomOut = htmlEl("button", {
      type: "button",
      className: "npdf-tb-btn npdf-tb-btn-icon",
      "data-tb-action": "zoom-out",
      title: "Zoom out",
      textContent: "-",
    });
    const btnFit = htmlEl("button", {
      type: "button",
      className: "npdf-tb-btn",
      "data-tb-action": "fit",
      title: "Fit page to viewport",
      textContent: "Fit",
    });
    const btnZoomIn = htmlEl("button", {
      type: "button",
      className: "npdf-tb-btn npdf-tb-btn-icon",
      "data-tb-action": "zoom-in",
      title: "Zoom in",
      textContent: "+",
    });
    const zoomPctEl = htmlEl("span", { className: "npdf-tb-zoom-pct", textContent: "100%" });

    const statusEl = htmlEl("span", { className: "npdf-tb-status", "data-tb-status": "1" });
    const crossBadgeEl = htmlEl("span", { className: "npdf-tb-cross-badge", hidden: true });

    const toolbar = htmlEl(
      "div",
      { className: "npdf-tb-toolbar" },
      htmlEl("div", { className: "npdf-tb-group" }, btnSelect, btnAddV, btnAddH, btnPan),
      htmlEl("div", { className: "npdf-tb-group" }, btnUndo, btnRedo, btnReset),
      htmlEl("div", { className: "npdf-tb-group" }, wordsLabel),
      htmlEl("div", { className: "npdf-tb-group" }, btnZoomOut, btnFit, btnZoomIn, zoomPctEl),
      htmlEl("div", { className: "npdf-tb-spacer" }),
      htmlEl("div", { className: "npdf-tb-status-wrap" }, statusEl, crossBadgeEl)
    );

    // Interactive Page Canvas Viewport
    const initAspect = (bounds.bottom - bounds.top) / Math.max(1, bounds.x1 - bounds.x0);
    const initHeight = Math.round(clamp(420 * initAspect + 48, 340, 560));

    const viewport = htmlEl("div", { className: "npdf-tb-viewport mode-select" });
    viewport.style.height = `${initHeight}px`;

    const svg = svgEl("svg", {
      class: "npdf-tb-svg",
      preserveAspectRatio: "none",
    });

    const gPage = svgEl("g", { class: "npdf-tb-page-layer" });
    const paperRect = svgEl("rect", { class: "npdf-tb-paper" });
    const pageImage = svgEl("image", { preserveAspectRatio: "none" });
    gPage.appendChild(paperRect);
    gPage.appendChild(pageImage);

    const gWords = svgEl("g", { class: "npdf-tb-words-layer" });
    const gCellHi = svgEl("g", { class: "npdf-tb-cellhi-layer" });
    const cellHiRect = svgEl("rect", { class: "npdf-tb-cellhi", display: "none" });
    gCellHi.appendChild(cellHiRect);

    const gGhost = svgEl("g", { class: "npdf-tb-ghost-layer", display: "none" });
    const ghostLine = svgEl("line", { class: "npdf-tb-ghost-line" });
    const ghostPillG = svgEl("g", { class: "npdf-tb-ghost-pill" });
    const ghostPillBg = svgEl("rect", { class: "npdf-tb-ghost-pill-bg", rx: "3", ry: "3" });
    const ghostPillTxt = svgEl("text", { class: "npdf-tb-ghost-pill-txt" });
    ghostPillG.appendChild(ghostPillBg);
    ghostPillG.appendChild(ghostPillTxt);
    gGhost.appendChild(ghostLine);
    gGhost.appendChild(ghostPillG);

    const gHLines = svgEl("g", { class: "npdf-tb-hlines-layer" });
    const gVLines = svgEl("g", { class: "npdf-tb-vlines-layer" });

    svg.appendChild(gPage);
    svg.appendChild(gWords);
    svg.appendChild(gCellHi);
    svg.appendChild(gGhost);
    svg.appendChild(gHLines);
    svg.appendChild(gVLines);

    const delBtn = htmlEl("button", {
      type: "button",
      className: "npdf-tb-delbtn",
      "data-tb-action": "delete-sel",
      hidden: true,
      title: "Delete selected line (Delete / Backspace)",
      textContent: "Delete",
    });

    viewport.appendChild(svg);
    viewport.appendChild(delBtn);

    const resizer = htmlEl("div", {
      className: "npdf-tb-resizer",
      title: "Drag to resize canvas height",
    });

    // Live Table Preview (directly below page)
    const previewMetaEl = htmlEl("span", { className: "npdf-tb-meta" });
    const headerCheckbox = htmlEl("input", {
      type: "checkbox",
      "data-tb-toggle": "header",
      checked: model.get("header_mode") === "first",
    });
    const headerLabel = htmlEl(
      "label",
      { className: "npdf-tb-check" },
      headerCheckbox,
      "First row as header"
    );
    const previewHdr = htmlEl(
      "div",
      { className: "npdf-tb-section-hdr" },
      htmlEl("div", { className: "npdf-tb-section-title" }, "Live Table Preview", previewMetaEl),
      headerLabel
    );
    const errorEl = htmlEl("div", { className: "npdf-tb-error", hidden: true });
    const tableWrap = htmlEl("div", { className: "npdf-tb-table-wrap" });
    const previewSection = htmlEl(
      "div",
      { className: "npdf-tb-preview", "data-tb-preview": "1" },
      previewHdr,
      errorEl,
      tableWrap
    );

    // Generated Code Panel (below Live Table Preview)
    const btnCopyCode = htmlEl("button", {
      type: "button",
      className: "npdf-tb-btn npdf-tb-copy-btn",
      "data-tb-action": "copy-code",
      textContent: "Copy code",
    });
    const codeHdr = htmlEl(
      "div",
      { className: "npdf-tb-section-hdr" },
      htmlEl("div", { className: "npdf-tb-section-title", textContent: "Natural PDF Code" }),
      btnCopyCode
    );
    const codePre = htmlEl("pre", {
      className: "npdf-tb-code-pre",
      "data-tb-code": "1",
    });
    const codeSection = htmlEl("div", { className: "npdf-tb-code-section" }, codeHdr, codePre);

    root.appendChild(toolbar);
    root.appendChild(viewport);
    root.appendChild(resizer);
    root.appendChild(previewSection);
    root.appendChild(codeSection);
    el.appendChild(root);

    // ---------------- Geometry & ViewBox Helpers ----------------
    function getViewportSize() {
      const rect = viewport.getBoundingClientRect();
      const w = viewport.clientWidth || rect.width || 0;
      const h = viewport.clientHeight || rect.height || 0;
      return { w, h };
    }

    function clientToPdf(clientX, clientY) {
      const rect = svg.getBoundingClientRect();
      const sx = clientX - rect.left;
      const sy = clientY - rect.top;
      return {
        sx,
        sy,
        px: vx + sx / scale,
        py: vy + sy / scale,
      };
    }

    function pdfToScreen(px, py) {
      return {
        sx: (px - vx) * scale,
        sy: (py - vy) * scale,
      };
    }

    function getVerticalPillY() {
      const invS = 1 / scale;
      return clamp(Math.max(bounds.top, vy + 20 * invS), bounds.top, bounds.bottom);
    }

    function getHorizontalPillX() {
      const invS = 1 / scale;
      return clamp(Math.max(bounds.x0, vx + 50 * invS), bounds.x0, bounds.x1);
    }

    function updateScaleVisuals() {
      const invS = 1 / scale;
      const hitW = (14 * invS).toFixed(3);
      const pillY = getVerticalPillY();
      const pillX = getHorizontalPillX();

      const vNodes = gVLines.children;
      for (let i = 0; i < vNodes.length; i++) {
        const g = vNodes[i];
        const hit = g.querySelector(".npdf-tb-hit");
        if (hit) hit.setAttribute("stroke-width", hitW);
        const pill = g.querySelector(".npdf-tb-pill-g");
        if (pill) {
          const val = Number(g.getAttribute("data-line-value"));
          pill.setAttribute("transform", `translate(${val}, ${pillY}) scale(${invS})`);
        }
      }

      const hNodes = gHLines.children;
      for (let i = 0; i < hNodes.length; i++) {
        const g = hNodes[i];
        const hit = g.querySelector(".npdf-tb-hit");
        if (hit) hit.setAttribute("stroke-width", hitW);
        const pill = g.querySelector(".npdf-tb-pill-g");
        if (pill) {
          const val = Number(g.getAttribute("data-line-value"));
          pill.setAttribute("transform", `translate(${pillX}, ${val}) scale(${invS})`);
        }
      }
    }

    function applyViewBox() {
      const { w, h } = getViewportSize();
      if (w < 10 || h < 10) return;
      svg.setAttribute("viewBox", `${vx} ${vy} ${w / scale} ${h / scale}`);
      updateScaleVisuals();
      updateDeleteButtonPos();
      const pct = fitScale > 0 ? Math.round((scale / fitScale) * 100) : 100;
      zoomPctEl.textContent = `${pct}%`;
    }

    function fitView() {
      const { w, h } = getViewportSize();
      if (w < 10 || h < 10) return;
      const bw = Math.max(1, bounds.x1 - bounds.x0);
      const bh = Math.max(1, bounds.bottom - bounds.top);
      const padTop = 28;
      const padRight = 24;
      const padBottom = 20;
      const padLeft = 52;
      const availW = Math.max(40, w - padLeft - padRight);
      const availH = Math.max(40, h - padTop - padBottom);
      fitScale = Math.min(availW / bw, availH / bh);
      scale = fitScale;
      const usedW = bw * scale;
      const usedH = bh * scale;
      const offsetX = padLeft + (availW - usedW) / 2;
      const offsetY = padTop + (availH - usedH) / 2;
      vx = bounds.x0 - offsetX / scale;
      vy = bounds.top - offsetY / scale;
      hasFitted = true;
      userTransformed = false;
      applyViewBox();
    }

    function zoomAt(factor, sx, sy) {
      const { w, h } = getViewportSize();
      if (w < 10 || h < 10) return;
      const minScale = Math.max(0.05, fitScale * 0.25);
      const maxScale = Math.max(fitScale * 16, 24);
      const nextScale = clamp(scale * factor, minScale, maxScale);
      if (nextScale === scale) return;
      const px = vx + sx / scale;
      const py = vy + sy / scale;
      scale = nextScale;
      vx = px - sx / scale;
      vy = py - sy / scale;
      userTransformed = true;
      applyViewBox();
    }

    // ---------------- History & Model Commits ----------------
    function updateHistoryButtons() {
      btnUndo.disabled = undoStack.length === 0;
      btnRedo.disabled = redoStack.length === 0;
    }

    function pushUndoSnapshot() {
      undoStack.push({
        verticals: verticals.slice(),
        horizontals: horizontals.slice(),
      });
      if (undoStack.length > MAX_UNDO_DEPTH) {
        undoStack.shift();
      }
      redoStack.length = 0;
      updateHistoryButtons();
    }

    function commitLines(nextV, nextH, recordUndo = true) {
      const changedV = nextV !== null && !arraysEqual(nextV, verticals);
      const changedH = nextH !== null && !arraysEqual(nextH, horizontals);
      if (!changedV && !changedH) return;

      if (recordUndo) {
        pushUndoSnapshot();
      }
      if (nextV !== null) {
        verticals = nextV.slice();
        // Keep optimistic local crossing counts until Python responds.
        crossingCounts = verticals.map((x) => countWordsCrossed(x, words, nextH || horizontals));
        model.set("verticals", verticals.slice());
      }
      if (nextH !== null) {
        horizontals = nextH.slice();
        model.set("horizontals", horizontals.slice());
      }
      if (typeof model.save_changes === "function") {
        model.save_changes();
      }
      renderLines();
      updateStatus();
      updateDeleteButtonPos();
    }

    function undo() {
      if (undoStack.length === 0) return;
      redoStack.push({
        verticals: verticals.slice(),
        horizontals: horizontals.slice(),
      });
      const prev = undoStack.pop();
      selected = null;
      updateHistoryButtons();
      commitLines(prev.verticals, prev.horizontals, false);
    }

    function redo() {
      if (redoStack.length === 0) return;
      undoStack.push({
        verticals: verticals.slice(),
        horizontals: horizontals.slice(),
      });
      const next = redoStack.pop();
      selected = null;
      updateHistoryButtons();
      commitLines(next.verticals, next.horizontals, false);
    }

    function resetLines() {
      const initV = toNumArray(model.get("initial_verticals"));
      const initH = toNumArray(model.get("initial_horizontals"));
      if (arraysEqual(initV, verticals) && arraysEqual(initH, horizontals)) return;
      selected = null;
      commitLines(initV, initH, true);
    }

    // ---------------- Line Editing Operations ----------------
    function addLine(axis, rawCoord) {
      const minVal = axis === "v" ? bounds.x0 : bounds.top;
      const maxVal = axis === "v" ? bounds.x1 : bounds.bottom;
      const val = r1(clamp(rawCoord, minVal, maxVal));
      const cur = axis === "v" ? verticals : horizontals;

      // Avoid adding duplicate within MIN_LINE_SPACING
      for (let i = 0; i < cur.length; i++) {
        if (Math.abs(cur[i] - val) < MIN_LINE_SPACING) {
          setSelected({ axis, index: i });
          return;
        }
      }

      const next = normalizeLines([...cur, val], minVal, maxVal);
      const newIdx = next.findIndex((x) => Math.abs(x - val) < 0.05);
      selected = newIdx >= 0 ? { axis, index: newIdx } : null;
      if (axis === "v") {
        commitLines(next, null, true);
      } else {
        commitLines(null, next, true);
      }
    }

    function deleteLine(axis, index) {
      const cur = axis === "v" ? verticals : horizontals;
      if (index < 0 || index >= cur.length) return;
      const next = cur.filter((_, i) => i !== index);
      selected = null;
      if (axis === "v") {
        commitLines(next, null, true);
      } else {
        commitLines(null, next, true);
      }
    }

    function deleteSelected() {
      if (!selected) return;
      deleteLine(selected.axis, selected.index);
    }

    // ---------------- Selection & Floating Delete Button ----------------
    function setSelected(nextSel) {
      selected = nextSel;
      const allLines = svg.querySelectorAll(".npdf-tb-line");
      for (let i = 0; i < allLines.length; i++) {
        const g = allLines[i];
        const axis = g.getAttribute("data-line-axis");
        const idx = Number(g.getAttribute("data-line-index"));
        const isSel = Boolean(selected && selected.axis === axis && selected.index === idx);
        g.classList.toggle("is-selected", isSel);
      }
      updateDeleteButtonPos();
    }

    function updateDeleteButtonPos() {
      if (!selected || (drag && drag.type === "line" && drag.moved)) {
        delBtn.hidden = true;
        return;
      }
      const arr = selected.axis === "v" ? verticals : horizontals;
      if (selected.index < 0 || selected.index >= arr.length) {
        delBtn.hidden = true;
        return;
      }
      const { w, h } = getViewportSize();
      if (w < 10 || h < 10) {
        delBtn.hidden = true;
        return;
      }
      const val = arr[selected.index];
      const btnW = delBtn.offsetWidth || 64;
      const btnH = delBtn.offsetHeight || 26;
      let left;
      let top;
      if (selected.axis === "v") {
        const pt = pdfToScreen(val, bounds.top);
        left = clamp(pt.sx + 10, 8, Math.max(8, w - btnW - 8));
        top = clamp(Math.max(pt.sy + 8, 10), 8, Math.max(8, h - btnH - 8));
      } else {
        const pt = pdfToScreen(bounds.x0, val);
        left = clamp(Math.max(pt.sx + 10, 56), 8, Math.max(8, w - btnW - 8));
        top = clamp(pt.sy - btnH / 2, 8, Math.max(8, h - btnH - 8));
      }
      delBtn.style.left = `${Math.round(left)}px`;
      delBtn.style.top = `${Math.round(top)}px`;
      delBtn.hidden = false;
    }

    // ---------------- Mode Switching ----------------
    function updateViewportClasses() {
      viewport.classList.toggle("mode-select", mode === "select");
      viewport.classList.toggle("mode-addv", mode === "addv");
      viewport.classList.toggle("mode-addh", mode === "addh");
      viewport.classList.toggle("mode-pan", mode === "pan");
      viewport.classList.toggle("is-space", spaceDown);
      viewport.classList.toggle("is-panning", Boolean(drag && drag.type === "pan"));
    }

    function setMode(nextMode) {
      mode = nextMode;
      btnSelect.classList.toggle("is-active", mode === "select");
      btnAddV.classList.toggle("is-active", mode === "addv");
      btnAddH.classList.toggle("is-active-h", mode === "addh");
      btnPan.classList.toggle("is-active", mode === "pan");
      if (mode !== "addv" && mode !== "addh") {
        hideGhost();
      }
      updateViewportClasses();
    }

    // ---------------- Rendering Functions ----------------
    function renderPage() {
      const bw = Math.max(1, bounds.x1 - bounds.x0);
      const bh = Math.max(1, bounds.bottom - bounds.top);
      paperRect.setAttribute("x", String(bounds.x0));
      paperRect.setAttribute("y", String(bounds.top));
      paperRect.setAttribute("width", String(bw));
      paperRect.setAttribute("height", String(bh));

      const uri = model.get("image_uri") || "";
      pageImage.setAttribute("x", String(bounds.x0));
      pageImage.setAttribute("y", String(bounds.top));
      pageImage.setAttribute("width", String(bw));
      pageImage.setAttribute("height", String(bh));
      if (uri) {
        pageImage.setAttribute("href", uri);
        pageImage.removeAttribute("display");
      } else {
        pageImage.removeAttribute("href");
        pageImage.setAttribute("display", "none");
      }
    }

    function renderWords() {
      gWords.innerHTML = "";
      gWords.style.display = showWords ? "" : "none";
      if (!Array.isArray(words) || words.length === 0) return;

      const frag = document.createDocumentFragment();
      for (let i = 0; i < words.length; i++) {
        const w = words[i];
        if (!w) continue;
        const x0 = Number(w.x0);
        const top = Number(w.top);
        const x1 = Number(w.x1);
        const bottom = Number(w.bottom);
        if (![x0, top, x1, bottom].every(Number.isFinite)) continue;
        const rect = svgEl("rect", {
          class: "npdf-tb-word",
          x: x0,
          y: top,
          width: Math.max(0.5, x1 - x0),
          height: Math.max(0.5, bottom - top),
        });
        const title = svgEl("title");
        const label = w.text !== undefined && w.text !== null ? String(w.text) : "";
        title.textContent = `${label} (${r1(x0)}, ${r1(top)}, ${r1(x1)}, ${r1(bottom)})`;
        rect.appendChild(title);
        frag.appendChild(rect);
      }
      gWords.appendChild(frag);
    }

    function buildLineGroup(axis, index, val, isCrossed, isSel) {
      const invS = 1 / scale;
      const hitW = (14 * invS).toFixed(3);
      const valRounded = r1(val);
      const cls = [
        "npdf-tb-line",
        axis === "v" ? "npdf-tb-line-v" : "npdf-tb-line-h",
        isCrossed ? "is-crossed" : "",
        isSel ? "is-selected" : "",
      ]
        .filter(Boolean)
        .join(" ");

      const g = svgEl("g", {
        class: cls,
        "data-line-axis": axis,
        "data-line-index": index,
        "data-line-value": valRounded,
      });

      const coords =
        axis === "v"
          ? { x1: val, y1: bounds.top, x2: val, y2: bounds.bottom }
          : { x1: bounds.x0, y1: val, x2: bounds.x1, y2: val };

      g.appendChild(svgEl("line", { class: "npdf-tb-halo", ...coords }));
      g.appendChild(svgEl("line", { class: "npdf-tb-stroke", ...coords }));
      g.appendChild(svgEl("line", { class: "npdf-tb-hit", ...coords, "stroke-width": hitW }));

      const pillG = svgEl("g", { class: "npdf-tb-pill-g" });
      if (axis === "v") {
        const pillY = getVerticalPillY();
        pillG.setAttribute("transform", `translate(${val}, ${pillY}) scale(${invS})`);
        pillG.appendChild(
          svgEl("rect", {
            class: "npdf-tb-pill-bg",
            x: -22,
            y: -18,
            width: 44,
            height: 15,
            rx: 3,
            ry: 3,
          })
        );
        const txt = svgEl("text", { class: "npdf-tb-pill-txt", x: 0, y: -10.5 });
        txt.textContent = String(valRounded);
        pillG.appendChild(txt);
      } else {
        const pillX = getHorizontalPillX();
        pillG.setAttribute("transform", `translate(${pillX}, ${val}) scale(${invS})`);
        pillG.appendChild(
          svgEl("rect", {
            class: "npdf-tb-pill-bg",
            x: -46,
            y: -7.5,
            width: 42,
            height: 15,
            rx: 3,
            ry: 3,
          })
        );
        const txt = svgEl("text", { class: "npdf-tb-pill-txt", x: -25, y: 0 });
        txt.textContent = String(valRounded);
        pillG.appendChild(txt);
      }
      g.appendChild(pillG);
      return g;
    }

    function renderLines() {
      gHLines.innerHTML = "";
      gVLines.innerHTML = "";

      const hFrag = document.createDocumentFragment();
      for (let i = 0; i < horizontals.length; i++) {
        const isSel = Boolean(selected && selected.axis === "h" && selected.index === i);
        hFrag.appendChild(buildLineGroup("h", i, horizontals[i], false, isSel));
      }
      gHLines.appendChild(hFrag);

      const vFrag = document.createDocumentFragment();
      for (let i = 0; i < verticals.length; i++) {
        const isCrossed = (crossingCounts[i] || 0) > 0;
        const isSel = Boolean(selected && selected.axis === "v" && selected.index === i);
        vFrag.appendChild(buildLineGroup("v", i, verticals[i], isCrossed, isSel));
      }
      gVLines.appendChild(vFrag);
    }

    function hideGhost() {
      gGhost.setAttribute("display", "none");
    }

    function showGhost(axis, rawCoord) {
      const invS = 1 / scale;
      if (axis === "v") {
        const x = r1(clamp(rawCoord, bounds.x0, bounds.x1));
        const crossed = countWordsCrossed(x, words, horizontals) > 0;
        ghostLine.setAttribute("x1", String(x));
        ghostLine.setAttribute("y1", String(bounds.top));
        ghostLine.setAttribute("x2", String(x));
        ghostLine.setAttribute("y2", String(bounds.bottom));
        ghostLine.classList.remove("is-h");
        ghostLine.classList.toggle("is-crossed", crossed);

        const pillY = getVerticalPillY();
        ghostPillG.setAttribute("transform", `translate(${x}, ${pillY}) scale(${invS})`);
        ghostPillBg.setAttribute("x", "-22");
        ghostPillBg.setAttribute("y", "-18");
        ghostPillBg.setAttribute("width", "44");
        ghostPillBg.setAttribute("height", "15");
        ghostPillBg.classList.remove("is-h");
        ghostPillBg.classList.toggle("is-crossed", crossed);
        ghostPillTxt.setAttribute("x", "0");
        ghostPillTxt.setAttribute("y", "-10.5");
        ghostPillTxt.textContent = String(x);
      } else {
        const y = r1(clamp(rawCoord, bounds.top, bounds.bottom));
        ghostLine.setAttribute("x1", String(bounds.x0));
        ghostLine.setAttribute("y1", String(y));
        ghostLine.setAttribute("x2", String(bounds.x1));
        ghostLine.setAttribute("y2", String(y));
        ghostLine.classList.add("is-h");
        ghostLine.classList.remove("is-crossed");

        const pillX = getHorizontalPillX();
        ghostPillG.setAttribute("transform", `translate(${pillX}, ${y}) scale(${invS})`);
        ghostPillBg.setAttribute("x", "-46");
        ghostPillBg.setAttribute("y", "-7.5");
        ghostPillBg.setAttribute("width", "42");
        ghostPillBg.setAttribute("height", "15");
        ghostPillBg.classList.add("is-h");
        ghostPillBg.classList.remove("is-crossed");
        ghostPillTxt.setAttribute("x", "-25");
        ghostPillTxt.setAttribute("y", "0");
        ghostPillTxt.textContent = String(y);
      }
      gGhost.removeAttribute("display");
    }

    function highlightCell(rowIdx, colIdx) {
      if (
        verticals.length < 2 ||
        horizontals.length < 2 ||
        rowIdx < 0 ||
        rowIdx + 1 >= horizontals.length ||
        colIdx < 0 ||
        colIdx + 1 >= verticals.length
      ) {
        cellHiRect.setAttribute("display", "none");
        return;
      }
      const x = verticals[colIdx];
      const y = horizontals[rowIdx];
      const w = verticals[colIdx + 1] - x;
      const h = horizontals[rowIdx + 1] - y;
      if (w <= 0 || h <= 0) {
        cellHiRect.setAttribute("display", "none");
        return;
      }
      cellHiRect.setAttribute("x", String(x));
      cellHiRect.setAttribute("y", String(y));
      cellHiRect.setAttribute("width", String(w));
      cellHiRect.setAttribute("height", String(h));
      cellHiRect.removeAttribute("display");
    }

    function clearCellHighlight() {
      cellHiRect.setAttribute("display", "none");
    }

    function updateStatus() {
      const msg = model.get("status_message");
      statusEl.textContent =
        typeof msg === "string" && msg.trim().length > 0
          ? msg
          : `${verticals.length}V × ${horizontals.length}H`;

      let crossedLines = 0;
      let totalWordsCrossed = 0;
      for (let i = 0; i < verticals.length; i++) {
        const c = crossingCounts[i] || 0;
        if (c > 0) {
          crossedLines += 1;
          totalWordsCrossed += c;
        }
      }
      if (crossedLines > 0) {
        crossBadgeEl.textContent = `${totalWordsCrossed} crossed`;
        crossBadgeEl.title = `${crossedLines} vertical line${crossedLines === 1 ? "" : "s"} cross${crossedLines === 1 ? "es" : ""} ${totalWordsCrossed} word${totalWordsCrossed === 1 ? "" : "s"}`;
        crossBadgeEl.hidden = false;
      } else {
        crossBadgeEl.hidden = true;
      }
    }

    function renderError() {
      const err = model.get("error_message");
      if (typeof err === "string" && err.trim().length > 0) {
        errorEl.textContent = err;
        errorEl.hidden = false;
      } else {
        errorEl.textContent = "";
        errorEl.hidden = true;
      }
    }

    function renderPreview() {
      const rows = model.get("preview_rows");
      const headerMode = model.get("header_mode") === "first" ? "first" : "none";
      headerCheckbox.checked = headerMode === "first";
      clearCellHighlight();
      tableWrap.innerHTML = "";

      if (!Array.isArray(rows) || rows.length === 0) {
        previewMetaEl.textContent = "0 rows";
        tableWrap.appendChild(
          htmlEl("div", {
            className: "npdf-tb-empty-msg",
            textContent:
              "No preview rows yet. Place at least 2 vertical and 2 horizontal guide lines to extract a table.",
          })
        );
        return;
      }

      let colCount = 0;
      for (let i = 0; i < rows.length; i++) {
        if (Array.isArray(rows[i]) && rows[i].length > colCount) {
          colCount = rows[i].length;
        }
      }

      const dataRowCount = headerMode === "first" ? Math.max(0, rows.length - 1) : rows.length;
      previewMetaEl.textContent =
        headerMode === "first"
          ? `${dataRowCount} row${dataRowCount === 1 ? "" : "s"} × ${colCount} col${colCount === 1 ? "" : "s"} (+ header)`
          : `${rows.length} row${rows.length === 1 ? "" : "s"} × ${colCount} col${colCount === 1 ? "" : "s"}`;

      const table = htmlEl("table", { className: "npdf-tb-table" });
      const thead = htmlEl("thead");
      const headTr = htmlEl("tr");
      headTr.appendChild(htmlEl("th", { className: "npdf-tb-idx", textContent: "#" }));

      if (headerMode === "first") {
        const hdrRow = Array.isArray(rows[0]) ? rows[0] : [];
        for (let c = 0; c < colCount; c++) {
          const raw = hdrRow[c];
          const isEmpty = raw === null || raw === undefined || String(raw).trim() === "";
          const text = isEmpty ? "" : String(raw);
          headTr.appendChild(
            htmlEl("th", {
              className: isEmpty ? "npdf-tb-empty" : undefined,
              "data-cell-row": "0",
              "data-cell-col": String(c),
              title: isEmpty ? "(empty)" : text,
              textContent: text,
            })
          );
        }
      } else {
        for (let c = 0; c < colCount; c++) {
          headTr.appendChild(htmlEl("th", { textContent: `Col ${c + 1}` }));
        }
      }
      thead.appendChild(headTr);
      table.appendChild(thead);

      const tbody = htmlEl("tbody");
      const startRow = headerMode === "first" ? 1 : 0;
      for (let r = startRow; r < rows.length; r++) {
        const row = Array.isArray(rows[r]) ? rows[r] : [];
        const tr = htmlEl("tr");
        const displayIdx = headerMode === "first" ? r : r + 1;
        tr.appendChild(htmlEl("td", { className: "npdf-tb-idx", textContent: String(displayIdx) }));
        for (let c = 0; c < colCount; c++) {
          const raw = row[c];
          const isEmpty = raw === null || raw === undefined || String(raw).trim() === "";
          const text = isEmpty ? "" : String(raw);
          tr.appendChild(
            htmlEl("td", {
              className: isEmpty ? "npdf-tb-empty" : undefined,
              "data-cell-row": String(r),
              "data-cell-col": String(c),
              title: isEmpty ? "(empty)" : text,
              textContent: text,
            })
          );
        }
        tbody.appendChild(tr);
      }
      table.appendChild(tbody);
      tableWrap.appendChild(table);
    }

    function renderCode() {
      const code = model.get("code");
      codePre.textContent = typeof code === "string" ? code : "";
    }

    // ---------------- Event Handlers ----------------
    function onToolbarClick(e) {
      const btn = e.target && e.target.closest ? e.target.closest("button") : null;
      if (!btn || btn.disabled) return;
      const tbMode = btn.getAttribute("data-tb-mode");
      if (tbMode) {
        setMode(tbMode);
        root.focus({ preventScroll: true });
        return;
      }
      const action = btn.getAttribute("data-tb-action");
      if (!action) return;
      if (action === "undo") {
        undo();
      } else if (action === "redo") {
        redo();
      } else if (action === "reset") {
        resetLines();
      } else if (action === "fit") {
        fitView();
      } else if (action === "zoom-in") {
        const { w, h } = getViewportSize();
        zoomAt(1.25, w / 2, h / 2);
      } else if (action === "zoom-out") {
        const { w, h } = getViewportSize();
        zoomAt(1 / 1.25, w / 2, h / 2);
      }
      root.focus({ preventScroll: true });
    }

    function onWordsToggle() {
      showWords = Boolean(wordsCheckbox.checked);
      gWords.style.display = showWords ? "" : "none";
    }

    function onHeaderToggle() {
      const nextMode = headerCheckbox.checked ? "first" : "none";
      model.set("header_mode", nextMode);
      if (typeof model.save_changes === "function") {
        model.save_changes();
      }
      renderPreview();
    }

    function fallbackCopyText(text) {
      const ta = document.createElement("textarea");
      ta.value = text;
      ta.style.position = "fixed";
      ta.style.left = "-9999px";
      ta.style.top = "0";
      document.body.appendChild(ta);
      ta.focus();
      ta.select();
      try {
        document.execCommand("copy");
      } catch (_) {
        // Ignore clipboard fallback errors in restricted contexts.
      }
      ta.remove();
    }

    function showCopiedFeedback() {
      btnCopyCode.textContent = "Copied!";
      btnCopyCode.classList.add("is-copied");
      if (copyTimer !== null) clearTimeout(copyTimer);
      copyTimer = setTimeout(() => {
        copyTimer = null;
        btnCopyCode.textContent = "Copy code";
        btnCopyCode.classList.remove("is-copied");
      }, 1500);
    }

    function onCopyCode() {
      const text = String(model.get("code") || "");
      if (navigator.clipboard && typeof navigator.clipboard.writeText === "function") {
        navigator.clipboard.writeText(text).then(
          () => showCopiedFeedback(),
          () => {
            fallbackCopyText(text);
            showCopiedFeedback();
          }
        );
      } else {
        fallbackCopyText(text);
        showCopiedFeedback();
      }
    }

    function onDelBtnPointerDown(e) {
      e.stopPropagation();
    }

    function onDelBtnClick(e) {
      e.stopPropagation();
      deleteSelected();
      root.focus({ preventScroll: true });
    }

    function onSvgPointerDown(e) {
      if (e.button !== 0 && e.button !== 1) return;
      root.focus({ preventScroll: true });

      const wantPan = e.button === 1 || spaceDown || mode === "pan";
      if (wantPan) {
        e.preventDefault();
        drag = {
          type: "pan",
          pointerId: e.pointerId,
          startClientX: e.clientX,
          startClientY: e.clientY,
          startVx: vx,
          startVy: vy,
          moved: false,
        };
        try {
          svg.setPointerCapture(e.pointerId);
        } catch (_) {}
        updateViewportClasses();
        return;
      }

      if (mode === "addv" || mode === "addh") {
        e.preventDefault();
        pendingAdd = {
          axis: mode === "addv" ? "v" : "h",
          pointerId: e.pointerId,
          startClientX: e.clientX,
          startClientY: e.clientY,
        };
        return;
      }

      // Select mode
      const lineEl =
        e.target && typeof e.target.closest === "function"
          ? e.target.closest("[data-line-axis]")
          : null;

      if (lineEl) {
        e.preventDefault();
        const axis = lineEl.getAttribute("data-line-axis");
        const index = Number(lineEl.getAttribute("data-line-index"));
        const arr = axis === "v" ? verticals : horizontals;
        if (index >= 0 && index < arr.length) {
          setSelected({ axis, index });
          drag = {
            type: "line",
            axis,
            index,
            lineEl,
            pointerId: e.pointerId,
            startVal: arr[index],
            curVal: arr[index],
            startClientX: e.clientX,
            startClientY: e.clientY,
            moved: false,
          };
          try {
            svg.setPointerCapture(e.pointerId);
          } catch (_) {}
        }
        return;
      }

      // Empty canvas in Select mode: drag to pan, simple click deselects
      drag = {
        type: "pan",
        pointerId: e.pointerId,
        startClientX: e.clientX,
        startClientY: e.clientY,
        startVx: vx,
        startVy: vy,
        moved: false,
        deselectOnClick: true,
      };
      try {
        svg.setPointerCapture(e.pointerId);
      } catch (_) {}
    }

    function updateDraggedLineDom(d, newVal) {
      const g = d.lineEl;
      const lines = g.querySelectorAll("line");
      for (let i = 0; i < lines.length; i++) {
        if (d.axis === "v") {
          lines[i].setAttribute("x1", String(newVal));
          lines[i].setAttribute("x2", String(newVal));
        } else {
          lines[i].setAttribute("y1", String(newVal));
          lines[i].setAttribute("y2", String(newVal));
        }
      }
      g.setAttribute("data-line-value", String(newVal));
      const invS = 1 / scale;
      const pill = g.querySelector(".npdf-tb-pill-g");
      if (pill) {
        if (d.axis === "v") {
          pill.setAttribute("transform", `translate(${newVal}, ${getVerticalPillY()}) scale(${invS})`);
        } else {
          pill.setAttribute("transform", `translate(${getHorizontalPillX()}, ${newVal}) scale(${invS})`);
        }
        const txt = pill.querySelector(".npdf-tb-pill-txt");
        if (txt) txt.textContent = String(newVal);
      }
      if (d.axis === "v") {
        const crossed = countWordsCrossed(newVal, words, horizontals) > 0;
        g.classList.toggle("is-crossed", crossed);
      }
    }

    function onWindowPointerMove(e) {
      if (!drag) return;

      if (drag.type === "resize") {
        const nextH = Math.round(clamp(drag.startH + (e.clientY - drag.startClientY), 240, 900));
        viewport.style.height = `${nextH}px`;
        applyViewBox();
        return;
      }

      const dx = e.clientX - drag.startClientX;
      const dy = e.clientY - drag.startClientY;
      if (!drag.moved && Math.hypot(dx, dy) > 2) {
        drag.moved = true;
        if (drag.type === "line") {
          delBtn.hidden = true;
        } else if (drag.type === "pan") {
          updateViewportClasses();
        }
      }

      if (!drag.moved) return;

      if (drag.type === "pan") {
        vx = drag.startVx - dx / scale;
        vy = drag.startVy - dy / scale;
        userTransformed = true;
        applyViewBox();
      } else if (drag.type === "line") {
        const { px, py } = clientToPdf(e.clientX, e.clientY);
        const minVal = drag.axis === "v" ? bounds.x0 : bounds.top;
        const maxVal = drag.axis === "v" ? bounds.x1 : bounds.bottom;
        const nextVal = r1(clamp(drag.axis === "v" ? px : py, minVal, maxVal));
        if (nextVal !== drag.curVal) {
          drag.curVal = nextVal;
          updateDraggedLineDom(drag, nextVal);
        }
      }
    }

    function onWindowPointerUp(e) {
      if (pendingAdd) {
        const pa = pendingAdd;
        pendingAdd = null;
        if (Math.hypot(e.clientX - pa.startClientX, e.clientY - pa.startClientY) < 8) {
          const { px, py } = clientToPdf(e.clientX, e.clientY);
          addLine(pa.axis, pa.axis === "v" ? px : py);
        }
      }

      if (!drag) return;
      const d = drag;
      drag = null;

      if (d.type === "resize") {
        resizer.classList.remove("is-dragging");
        return;
      }

      try {
        if (svg.hasPointerCapture && svg.hasPointerCapture(d.pointerId)) {
          svg.releasePointerCapture(d.pointerId);
        }
      } catch (_) {}

      updateViewportClasses();

      if (d.type === "pan") {
        if (!d.moved && d.deselectOnClick && selected) {
          setSelected(null);
        }
        return;
      }

      if (d.type === "line") {
        if (d.moved && d.curVal !== d.startVal) {
          const cur = d.axis === "v" ? verticals : horizontals;
          const minVal = d.axis === "v" ? bounds.x0 : bounds.top;
          const maxVal = d.axis === "v" ? bounds.x1 : bounds.bottom;
          const replaced = cur.slice();
          replaced[d.index] = d.curVal;
          const next = normalizeLines(replaced, minVal, maxVal);
          const newIdx = next.findIndex((v) => Math.abs(v - d.curVal) < 0.5);
          selected = newIdx >= 0 ? { axis: d.axis, index: newIdx } : null;
          if (d.axis === "v") {
            commitLines(next, null, true);
          } else {
            commitLines(null, next, true);
          }
        } else {
          if (d.moved) renderLines();
          updateDeleteButtonPos();
        }
      }
    }

    function onSvgPointerMove(e) {
      if (drag || spaceDown) {
        hideGhost();
        return;
      }
      if (mode === "addv" || mode === "addh") {
        const { px, py } = clientToPdf(e.clientX, e.clientY);
        showGhost(mode === "addv" ? "v" : "h", mode === "addv" ? px : py);
      } else {
        hideGhost();
      }
    }

    function onSvgPointerLeave() {
      hideGhost();
    }

    function onSvgDblClick(e) {
      if (mode !== "select") return;
      e.preventDefault();
      const lineEl =
        e.target && typeof e.target.closest === "function"
          ? e.target.closest("[data-line-axis]")
          : null;
      if (lineEl) {
        const axis = lineEl.getAttribute("data-line-axis");
        const idx = Number(lineEl.getAttribute("data-line-index"));
        deleteLine(axis, idx);
        return;
      }
      const { px, py } = clientToPdf(e.clientX, e.clientY);
      if (e.shiftKey) {
        addLine("h", py);
      } else {
        addLine("v", px);
      }
    }

    function onViewportWheel(e) {
      e.preventDefault();
      const rect = svg.getBoundingClientRect();
      const sx = e.clientX - rect.left;
      const sy = e.clientY - rect.top;
      const rawDelta =
        e.deltaMode === 1 ? e.deltaY * 16 : e.deltaMode === 2 ? e.deltaY * 200 : e.deltaY;
      const clampedDelta = clamp(rawDelta, -240, 240);
      const factor = Math.exp(-clampedDelta * 0.0022);
      zoomAt(factor, sx, sy);
    }

    function onResizerPointerDown(e) {
      if (e.button !== 0) return;
      e.preventDefault();
      drag = {
        type: "resize",
        startClientY: e.clientY,
        startH: viewport.getBoundingClientRect().height || 460,
      };
      resizer.classList.add("is-dragging");
    }

    function onTableMouseOver(e) {
      const cell =
        e.target && typeof e.target.closest === "function"
          ? e.target.closest("[data-cell-row][data-cell-col]")
          : null;
      if (!cell) {
        clearCellHighlight();
        return;
      }
      const r = Number(cell.getAttribute("data-cell-row"));
      const c = Number(cell.getAttribute("data-cell-col"));
      if (Number.isInteger(r) && Number.isInteger(c)) {
        highlightCell(r, c);
      }
    }

    function onTableMouseLeave() {
      clearCellHighlight();
    }

    function onRootPointerEnter() {
      isHovered = true;
    }

    function onRootPointerLeave() {
      isHovered = false;
    }

    function isWidgetKeyActive(e) {
      if (isEditableTarget(e.target) || isEditableTarget(document.activeElement)) {
        return false;
      }
      return root.contains(document.activeElement) || isHovered;
    }

    function onDocumentKeyDown(e) {
      if (!isWidgetKeyActive(e)) return;

      const key = e.key;
      const lower = key.toLowerCase();
      const mod = e.ctrlKey || e.metaKey;

      if (mod && lower === "z") {
        e.preventDefault();
        if (e.shiftKey) {
          redo();
        } else {
          undo();
        }
        return;
      }
      if (mod && lower === "y") {
        e.preventDefault();
        redo();
        return;
      }
      if (mod || e.altKey) return;

      if (key === " ") {
        if (!spaceDown) {
          spaceDown = true;
          hideGhost();
          updateViewportClasses();
        }
        e.preventDefault();
        return;
      }

      if (key === "Delete" || key === "Backspace") {
        if (selected) {
          e.preventDefault();
          deleteSelected();
        }
        return;
      }

      if (key === "Escape") {
        if (selected) {
          setSelected(null);
        } else if (mode !== "select") {
          setMode("select");
        }
        return;
      }

      if (lower === "v") {
        setMode("select");
      } else if (lower === "c") {
        setMode("addv");
      } else if (lower === "r") {
        setMode("addh");
      } else if (lower === "h") {
        setMode("pan");
      } else if (key === "0") {
        fitView();
      } else if (key === "=" || key === "+") {
        const { w, h } = getViewportSize();
        zoomAt(1.25, w / 2, h / 2);
      } else if (key === "-") {
        const { w, h } = getViewportSize();
        zoomAt(1 / 1.25, w / 2, h / 2);
      }
    }

    function onDocumentKeyUp(e) {
      if (e.key === " " && spaceDown) {
        spaceDown = false;
        updateViewportClasses();
      }
    }

    // ---------------- Wire DOM Listeners ----------------
    toolbar.addEventListener("click", onToolbarClick);
    wordsCheckbox.addEventListener("change", onWordsToggle);
    headerCheckbox.addEventListener("change", onHeaderToggle);
    btnCopyCode.addEventListener("click", onCopyCode);
    delBtn.addEventListener("pointerdown", onDelBtnPointerDown);
    delBtn.addEventListener("click", onDelBtnClick);

    svg.addEventListener("pointerdown", onSvgPointerDown);
    svg.addEventListener("pointermove", onSvgPointerMove);
    svg.addEventListener("pointerleave", onSvgPointerLeave);
    svg.addEventListener("dblclick", onSvgDblClick);
    viewport.addEventListener("wheel", onViewportWheel, { passive: false });
    resizer.addEventListener("pointerdown", onResizerPointerDown);

    tableWrap.addEventListener("mouseover", onTableMouseOver);
    tableWrap.addEventListener("mouseleave", onTableMouseLeave);

    root.addEventListener("pointerenter", onRootPointerEnter);
    root.addEventListener("pointerleave", onRootPointerLeave);

    window.addEventListener("pointermove", onWindowPointerMove);
    window.addEventListener("pointerup", onWindowPointerUp);
    window.addEventListener("pointercancel", onWindowPointerUp);
    document.addEventListener("keydown", onDocumentKeyDown);
    document.addEventListener("keyup", onDocumentKeyUp);

    // ResizeObserver for initial fit and responsive layout
    let ro = null;
    if (typeof ResizeObserver === "function") {
      ro = new ResizeObserver(() => {
        const { w, h } = getViewportSize();
        if (w < 10 || h < 10) return;
        if (!hasFitted || !userTransformed) {
          fitView();
        } else {
          applyViewBox();
        }
      });
      ro.observe(viewport);
    }

    // ---------------- Reactive Model Subscriptions ----------------
    const modelBindings = [];
    function bindModel(eventName, handler) {
      if (typeof model.on === "function") {
        model.on(eventName, handler);
        modelBindings.push([eventName, handler]);
      }
    }

    bindModel("change:verticals", () => {
      verticals = toNumArray(model.get("verticals"));
      if (selected && selected.axis === "v" && selected.index >= verticals.length) {
        selected = null;
      }
      renderLines();
      updateStatus();
      updateDeleteButtonPos();
    });

    bindModel("change:horizontals", () => {
      horizontals = toNumArray(model.get("horizontals"));
      if (selected && selected.axis === "h" && selected.index >= horizontals.length) {
        selected = null;
      }
      renderLines();
      updateStatus();
      updateDeleteButtonPos();
    });

    bindModel("change:crossing_counts", () => {
      crossingCounts = toNumArray(model.get("crossing_counts"));
      renderLines();
      updateStatus();
    });

    bindModel("change:preview_rows", () => {
      renderPreview();
    });

    bindModel("change:header_mode", () => {
      renderPreview();
    });

    bindModel("change:code", () => {
      renderCode();
    });

    bindModel("change:status_message", () => {
      updateStatus();
    });

    bindModel("change:error_message", () => {
      renderError();
    });

    bindModel("change:image_uri", () => {
      renderPage();
    });

    bindModel("change:bounds", () => {
      bounds = normalizeBounds(model.get("bounds"));
      renderPage();
      renderLines();
      fitView();
    });

    bindModel("change:words", () => {
      words = Array.isArray(model.get("words")) ? model.get("words") : [];
      renderWords();
    });

    // ---------------- Initial Render ----------------
    renderPage();
    renderWords();
    renderLines();
    updateStatus();
    renderError();
    renderPreview();
    renderCode();
    updateHistoryButtons();
    fitView();

    // ---------------- Cleanup ----------------
    return () => {
      if (copyTimer !== null) {
        clearTimeout(copyTimer);
        copyTimer = null;
      }
      if (ro) {
        ro.disconnect();
        ro = null;
      }
      window.removeEventListener("pointermove", onWindowPointerMove);
      window.removeEventListener("pointerup", onWindowPointerUp);
      window.removeEventListener("pointercancel", onWindowPointerUp);
      document.removeEventListener("keydown", onDocumentKeyDown);
      document.removeEventListener("keyup", onDocumentKeyUp);

      toolbar.removeEventListener("click", onToolbarClick);
      wordsCheckbox.removeEventListener("change", onWordsToggle);
      headerCheckbox.removeEventListener("change", onHeaderToggle);
      btnCopyCode.removeEventListener("click", onCopyCode);
      delBtn.removeEventListener("pointerdown", onDelBtnPointerDown);
      delBtn.removeEventListener("click", onDelBtnClick);
      svg.removeEventListener("pointerdown", onSvgPointerDown);
      svg.removeEventListener("pointermove", onSvgPointerMove);
      svg.removeEventListener("pointerleave", onSvgPointerLeave);
      svg.removeEventListener("dblclick", onSvgDblClick);
      viewport.removeEventListener("wheel", onViewportWheel);
      resizer.removeEventListener("pointerdown", onResizerPointerDown);
      tableWrap.removeEventListener("mouseover", onTableMouseOver);
      tableWrap.removeEventListener("mouseleave", onTableMouseLeave);
      root.removeEventListener("pointerenter", onRootPointerEnter);
      root.removeEventListener("pointerleave", onRootPointerLeave);

      if (typeof model.off === "function") {
        for (const [eventName, handler] of modelBindings) {
          model.off(eventName, handler);
        }
      }
      root.remove();
    };
  },
};
