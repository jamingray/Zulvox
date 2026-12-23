// Zulvox Web UI Overlay Runtime (v2.5.0) — renders SceneDocument.ui with 9-slice borders,
// @stringKey localization, {binding} interpolation, and live interactive widget dispatch.
// Also exports DOM-free validateUiDocument() for Node.js selftest-web.mjs verification.

export function resolveUiText(node, strings = {}, bindings = {}) {
  let raw = node?.text ?? "";
  if (node?.textKey) {
    if (Object.prototype.hasOwnProperty.call(strings, node.textKey)) {
      raw = String(strings[node.textKey]);
    } else {
      raw = String(node.text ?? node.textKey);
    }
  }
  return String(raw).replace(/\{([^}]+)\}/g, (match, key) => {
    return Object.prototype.hasOwnProperty.call(bindings, key) ? String(bindings[key]) : match;
  });
}

function walkNodes(node, fn, depth = 0) {
  if (!node) return;
  fn(node, depth);
  for (const child of node.children || []) {
    walkNodes(child, fn, depth + 1);
  }
}

/**
 * Headless DOM-free validation of SceneDocument.ui (used by Node selftest-web.mjs).
 */
export function validateUiDocument(sceneJson, bindings = {}, strings = {}) {
  const doc = sceneJson?.ui;
  if (!doc) {
    return { ok: true, nodeCount: 0, errors: [] };
  }
  const errors = [];
  let nodeCount = 0;
  const mergedStrings = { ...(sceneJson?.meta?.strings || {}), ...strings };
  if (!doc.root || !doc.root.id) {
    return { ok: false, nodeCount: 0, errors: ["SceneDocument.ui missing root node"] };
  }
  walkNodes(doc.root, (node) => {
    nodeCount += 1;
    if (!node.id || !node.kind) {
      errors.push(`UI node missing id or kind`);
      return;
    }
    const st = node.style || {};
    if (st.width != null && (!Number.isFinite(st.width) || st.width < 0)) {
      errors.push(`UI node '${node.id}' has invalid width: ${st.width}`);
    }
    if (st.height != null && (!Number.isFinite(st.height) || st.height < 0)) {
      errors.push(`UI node '${node.id}' has invalid height: ${st.height}`);
    }
    if (node.textKey && !Object.prototype.hasOwnProperty.call(mergedStrings, node.textKey)) {
      errors.push(`UI node '${node.id}' references missing string key '${node.textKey}'`);
    }
    if (st.slice != null && (!Array.isArray(st.slice) || st.slice.length !== 4)) {
      errors.push(`UI node '${node.id}' has invalid 9-slice insets`);
    }
  });
  return { ok: errors.length === 0, nodeCount, errors };
}

function applyNodeStyle(el, node) {
  const st = node.style || {};
  el.style.display = node.visible === false ? "none" : "flex";
  el.style.boxSizing = "border-box";
  el.style.flexDirection = st.direction === "row" ? "row" : "column";
  if (st.alignItems) {
    const map = { start: "flex-start", center: "center", end: "flex-end", stretch: "stretch" };
    el.style.alignItems = map[st.alignItems] || st.alignItems;
  }
  if (st.justifyContent) {
    const map = { start: "flex-start", center: "center", end: "flex-end", "space-between": "space-between" };
    el.style.justifyContent = map[st.justifyContent] || st.justifyContent;
  }
  if (st.position === "absolute") {
    el.style.position = "absolute";
    if (st.left != null) el.style.left = `${st.left}px`;
    if (st.top != null) el.style.top = `${st.top}px`;
    if (st.right != null) el.style.right = `${st.right}px`;
    if (st.bottom != null) el.style.bottom = `${st.bottom}px`;
  } else {
    el.style.position = "relative";
  }
  if (st.width != null) el.style.width = `${st.width}px`;
  if (st.height != null) el.style.height = `${st.height}px`;
  if (st.widthPct != null) el.style.width = `${st.widthPct}%`;
  if (st.heightPct != null) el.style.height = `${st.heightPct}%`;
  if (st.flexGrow != null) el.style.flexGrow = String(st.flexGrow);
  if (st.gap != null) el.style.gap = `${st.gap}px`;
  if (Array.isArray(st.padding)) {
    el.style.padding = st.padding.map((v) => `${v}px`).join(" ");
  }
  if (st.background) el.style.background = st.background;
  if (st.color) el.style.color = st.color;
  if (st.borderWidth != null) {
    el.style.borderStyle = st.borderWidth > 0 ? "solid" : "none";
    el.style.borderWidth = `${st.borderWidth}px`;
    el.style.borderColor = st.borderColor || "#475569";
  }
  if (st.borderRadius != null) el.style.borderRadius = `${st.borderRadius}px`;
  if (st.fontSize != null) el.style.fontSize = `${st.fontSize}px`;
  if (st.opacity != null) el.style.opacity = String(st.opacity);
  if (st.overflowY === "scroll" || st.overflowY === "auto") el.style.overflowY = "auto";
  if (Array.isArray(st.slice) && st.slice.length === 4) {
    el.dataset.slice = st.slice.join(" ");
    if (node.imageAsset) {
      el.style.borderImageSource = `url("./${node.imageAsset}")`;
      el.style.borderImageSlice = `${st.slice.join(" ")} fill`;
      el.style.borderImageWidth = `${st.slice.map((v) => `${v}px`).join(" ")}`;
      el.style.borderImageRepeat = "stretch";
    } else {
      el.style.boxShadow = "inset 0 0 0 1px rgba(148, 163, 184, 0.25)";
    }
  }
}

export class ZulvoxWebUi {
  constructor(container, sim, strings = {}) {
    this.container = container;
    this.sim = sim;
    this.strings = { ...(sim?.scene?.meta?.strings || {}), ...strings };
    this.nodeEls = new Map();
  }

  setStrings(strings) {
    this.strings = { ...(this.sim?.scene?.meta?.strings || {}), ...strings };
    this.update();
  }

  mount() {
    if (!this.container) return;
    this.container.innerHTML = "";
    this.nodeEls.clear();
    const doc = this.sim?.scene?.ui;
    if (!doc?.root) return;
    const rootEl = this._buildNode(doc.root);
    rootEl.style.pointerEvents = "none";
    this.container.appendChild(rootEl);
    this.update();
  }

  _buildNode(node) {
    let el;
    const kind = String(node.kind || "container").toLowerCase();
    if (kind === "button") {
      el = document.createElement("button");
      el.type = "button";
      el.style.pointerEvents = "auto";
      el.addEventListener("click", () => {
        this.sim.dispatchUiClick(node.id, node.action || null);
        this.update();
      });
    } else if (kind === "slider") {
      el = document.createElement("input");
      el.type = "range";
      el.style.pointerEvents = "auto";
      el.min = String(node.min ?? 0);
      el.max = String(node.max ?? 1);
      el.step = String(node.step ?? 0.05);
      el.value = String(node.value ?? 0.5);
      el.addEventListener("input", () => {
        this.sim.dispatchUiValueChange(node.id, node.action || null, Number(el.value));
      });
    } else if (kind === "toggle") {
      el = document.createElement("label");
      el.style.pointerEvents = "auto";
      el.style.gap = "6px";
      const cb = document.createElement("input");
      cb.type = "checkbox";
      cb.checked = Boolean(node.checked);
      cb.addEventListener("change", () => {
        this.sim.dispatchUiValueChange(node.id, node.action || null, cb.checked);
      });
      const span = document.createElement("span");
      el.appendChild(cb);
      el.appendChild(span);
    } else if (kind === "dropdown") {
      el = document.createElement("select");
      el.style.pointerEvents = "auto";
      for (const [idx, opt] of (node.options || []).entries()) {
        const o = document.createElement("option");
        o.value = String(idx);
        o.textContent = String(opt);
        if (idx === (node.selectedIndex ?? 0)) o.selected = true;
        el.appendChild(o);
      }
      el.addEventListener("change", () => {
        this.sim.dispatchUiValueChange(node.id, node.action || null, Number(el.value));
      });
    } else if (kind === "image" && node.imageAsset && !node.style?.slice) {
      el = document.createElement("img");
      el.src = `./${node.imageAsset}`;
      el.alt = node.id;
    } else {
      el = document.createElement("div");
      if (kind === "panel" || kind === "scrollview" || node.action) {
        el.style.pointerEvents = kind === "scrollview" || node.action ? "auto" : "none";
      } else {
        el.style.pointerEvents = "none";
      }
    }
    el.id = `zv-ui-${node.id}`;
    el.className = `zv-ui-node zv-ui-${kind}`;
    applyNodeStyle(el, node);
    this.nodeEls.set(node.id, { el, node, kind });

    for (const child of node.children || []) {
      el.appendChild(this._buildNode(child));
    }
    return el;
  }

  update() {
    if (!this.sim) return;
    const bindings = this.sim.uiBindings();
    for (const { el, node, kind } of this.nodeEls.values()) {
      if (kind === "text" || kind === "badge" || kind === "button") {
        if ((node.text || node.textKey) && (!node.children || node.children.length === 0)) {
          el.textContent = resolveUiText(node, this.strings, bindings);
        }
      } else if (kind === "toggle") {
        const span = el.querySelector("span");
        if (span) span.textContent = resolveUiText(node, this.strings, bindings);
      } else if (kind === "progressbar") {
        const maxV = node.max || 1;
        const pct = Math.max(0, Math.min(100, ((node.value ?? 0) / maxV) * 100));
        el.style.background = `linear-gradient(90deg, ${node.style?.color || "#22c55e"} ${pct}%, ${node.style?.background || "#1e293b"} ${pct}%)`;
      }
    }
  }
}
