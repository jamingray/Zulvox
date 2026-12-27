#!/usr/bin/env node
// Zero-npm headless Chrome/Edge CDP verification harness for Zulvox Web exports (X2).
// Uses Node 23 built-in WebSocket + node:http + node:child_process.

import fs from "node:fs";
import path from "node:path";
import os from "node:os";
import http from "node:http";
import { spawn } from "node:child_process";

const MIME_TYPES = {
  ".html": "text/html; charset=utf-8",
  ".js": "application/javascript; charset=utf-8",
  ".mjs": "application/javascript; charset=utf-8",
  ".css": "text/css; charset=utf-8",
  ".json": "application/json; charset=utf-8",
  ".wasm": "application/wasm",
  ".wgsl": "text/plain; charset=utf-8",
  ".cube": "text/plain; charset=utf-8",
  ".txt": "text/plain; charset=utf-8",
  ".png": "image/png",
  ".jpg": "image/jpeg",
  ".jpeg": "image/jpeg",
  ".glb": "model/gltf-binary",
  ".ktx2": "image/ktx2",
  ".wav": "audio/wav",
  ".ogg": "audio/ogg",
  ".mp3": "audio/mpeg",
  ".zpak": "application/octet-stream",
};

function parseArgs(argv) {
  const opts = {
    bundleDir: null,
    backend: "auto",
    selftest: "all",
    browser: process.env.ZULVOX_BROWSER_BIN || null,
    screenshot: null,
    timeoutMs: 30000,
    json: true,
  };
  for (let i = 0; i < argv.length; i++) {
    const arg = argv[i];
    if (arg === "--backend" && i + 1 < argv.length) opts.backend = argv[++i];
    else if (arg === "--selftest" && i + 1 < argv.length) opts.selftest = argv[++i];
    else if (arg === "--browser" && i + 1 < argv.length) opts.browser = argv[++i];
    else if (arg === "--screenshot" && i + 1 < argv.length) opts.screenshot = argv[++i];
    else if (arg === "--timeout-ms" && i + 1 < argv.length) opts.timeoutMs = Math.max(2000, Number(argv[++i]) || 30000);
    else if (arg === "--json") opts.json = true;
    else if (!arg.startsWith("-") && !opts.bundleDir) opts.bundleDir = arg;
  }
  return opts;
}

function findBrowserExecutable(explicitPath) {
  if (explicitPath) {
    if (fs.existsSync(explicitPath)) return explicitPath;
    throw new Error(`Specified browser executable not found: ${explicitPath}`);
  }
  const candidates = process.platform === "win32"
    ? [
        "C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe",
        "C:\\Program Files (x86)\\Microsoft\\Edge\\Application\\msedge.exe",
        "C:\\Program Files\\Microsoft\\Edge\\Application\\msedge.exe",
      ]
    : process.platform === "darwin"
      ? [
          "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
          "/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge",
          "/Applications/Chromium.app/Contents/MacOS/Chromium",
        ]
      : [
          "/usr/bin/google-chrome",
          "/usr/bin/chromium",
          "/usr/bin/chromium-browser",
          "/usr/bin/microsoft-edge",
        ];
  for (const p of candidates) {
    if (fs.existsSync(p)) return p;
  }
  throw new Error(`No supported headless Chromium/Chrome/Edge binary found (checked: ${candidates.join(", ")})`);
}

function startStaticServer(rootDir) {
  const absRoot = path.resolve(rootDir);
  return new Promise((resolve, reject) => {
    const server = http.createServer((req, res) => {
      try {
        const urlPath = decodeURIComponent((req.url || "/").split("?")[0]);
        if (urlPath === "/favicon.ico") {
          res.writeHead(204);
          res.end();
          return;
        }
        const rel = urlPath === "/" ? "index.html" : urlPath.replace(/^\/+/, "");
        const target = path.resolve(absRoot, rel);
        if (target !== absRoot && !target.startsWith(absRoot + path.sep)) {
          res.writeHead(403);
          res.end("Forbidden");
          return;
        }
        if (!fs.existsSync(target) || fs.statSync(target).isDirectory()) {
          res.writeHead(404);
          res.end("Not found");
          return;
        }
        const ext = path.extname(target).toLowerCase();
        res.writeHead(200, {
          "Content-Type": MIME_TYPES[ext] || "application/octet-stream",
          "Cache-Control": "no-store",
        });
        fs.createReadStream(target).pipe(res);
      } catch (err) {
        res.writeHead(500);
        res.end(String(err.message || err));
      }
    });
    server.on("error", reject);
    server.listen(0, "127.0.0.1", () => {
      const addr = server.address();
      resolve({ server, port: addr.port });
    });
  });
}

function launchHeadlessBrowser(browserPath, userDataDir, backend, timeoutMs) {
  return new Promise((resolve, reject) => {
    const args = [
      "--headless=new",
      "--remote-debugging-port=0",
      `--user-data-dir=${userDataDir}`,
      "--no-first-run",
      "--no-default-browser-check",
      "--disable-background-timer-throttling",
      "--disable-renderer-backgrounding",
      "--disable-dev-shm-usage",
      "--window-size=1280,720",
    ];
    if (backend === "canvas2d") {
      args.push("--disable-gpu");
    } else if (process.platform === "linux") {
      args.push("--no-sandbox");
    }
    args.push("about:blank");

    const proc = spawn(browserPath, args, {
      stdio: ["ignore", "pipe", "pipe"],
      windowsHide: true,
    });

    let settled = false;
    let stderrBuf = "";
    const timer = setTimeout(() => {
      if (!settled) {
        settled = true;
        try { proc.kill(); } catch (_) {}
        reject(new Error(`Timed out waiting for DevTools WebSocket URL from ${browserPath}: ${stderrBuf}`));
      }
    }, Math.min(timeoutMs, 15000));

    const tryActivePort = () => {
      const portFile = path.join(userDataDir, "DevToolsActivePort");
      if (fs.existsSync(portFile)) {
        const lines = fs.readFileSync(portFile, "utf8").trim().split(/\r?\n/);
        if (lines.length >= 2 && lines[0] && lines[1]) {
          return `ws://127.0.0.1:${lines[0].trim()}${lines[1].trim()}`;
        }
      }
      return null;
    };

    const pollInterval = setInterval(() => {
      if (settled) return;
      const ws = tryActivePort();
      if (ws) {
        settled = true;
        clearTimeout(timer);
        clearInterval(pollInterval);
        resolve({ proc, wsUrl: ws });
      }
    }, 50);

    proc.stderr.on("data", (chunk) => {
      stderrBuf += chunk.toString("utf8");
      const m = stderrBuf.match(/DevTools listening on (ws:\/\/[^\s]+)/);
      if (m && !settled) {
        settled = true;
        clearTimeout(timer);
        clearInterval(pollInterval);
        resolve({ proc, wsUrl: m[1] });
      }
    });

    proc.on("error", (err) => {
      if (!settled) {
        settled = true;
        clearTimeout(timer);
        clearInterval(pollInterval);
        reject(err);
      }
    });
    proc.on("exit", (code) => {
      if (!settled) {
        settled = true;
        clearTimeout(timer);
        clearInterval(pollInterval);
        reject(new Error(`Browser exited early with code ${code}: ${stderrBuf}`));
      }
    });
  });
}

class CdpClient {
  constructor(wsUrl) {
    this.wsUrl = wsUrl;
    this.ws = null;
    this.nextId = 1;
    this.pending = new Map();
    this.listeners = new Map();
  }

  async connect() {
    if (typeof WebSocket !== "function") {
      throw new Error("Node 23+ built-in WebSocket is required");
    }
    await new Promise((resolve, reject) => {
      const ws = new WebSocket(this.wsUrl);
      this.ws = ws;
      ws.addEventListener("open", () => resolve());
      ws.addEventListener("error", (ev) => reject(new Error(`CDP WebSocket error: ${ev.message || "connection failed"}`)));
      ws.addEventListener("message", (ev) => {
        const msg = JSON.parse(typeof ev.data === "string" ? ev.data : Buffer.from(ev.data).toString("utf8"));
        if (msg.id != null) {
          const entry = this.pending.get(msg.id);
          if (entry) {
            this.pending.delete(msg.id);
            if (msg.error) entry.reject(new Error(`CDP ${entry.method}: ${msg.error.message || JSON.stringify(msg.error)}`));
            else entry.resolve(msg.result);
          }
        } else if (msg.method) {
          const cbs = this.listeners.get(msg.method) || [];
          for (const cb of cbs) cb(msg.params || {}, msg.sessionId || null);
        }
      });
    });
  }

  on(method, fn) {
    if (!this.listeners.has(method)) this.listeners.set(method, []);
    this.listeners.get(method).push(fn);
  }

  send(method, params = {}, sessionId = null) {
    const id = this.nextId++;
    const payload = sessionId ? { id, method, params, sessionId } : { id, method, params };
    return new Promise((resolve, reject) => {
      this.pending.set(id, { resolve, reject, method });
      this.ws.send(JSON.stringify(payload));
    });
  }

  close() {
    try {
      if (this.ws) this.ws.close();
    } catch (_) {}
  }
}

async function run() {
  const started = Date.now();
  const opts = parseArgs(process.argv.slice(2));
  if (!opts.bundleDir) {
    console.error("Usage: node tools/browser-verify.mjs <web-bundle-dir> [--backend auto|webgpu|webgl2|canvas2d] [--selftest all|<name>] [--browser <path>] [--screenshot <path>]");
    process.exit(2);
  }
  const bundleDir = path.resolve(opts.bundleDir);
  if (!fs.existsSync(path.join(bundleDir, "index.html"))) {
    throw new Error(`Web bundle missing index.html: ${bundleDir}`);
  }

  const browserPath = findBrowserExecutable(opts.browser);
  const { server, port } = await startStaticServer(bundleDir);
  const userDataDir = fs.mkdtempSync(path.join(os.tmpdir(), "zulvox-cdp-"));

  let proc = null;
  let cdp = null;
  const consoleErrors = [];
  const pageErrors = [];
  const failures = [];

  try {
    const launched = await launchHeadlessBrowser(browserPath, userDataDir, opts.backend, opts.timeoutMs);
    proc = launched.proc;
    cdp = new CdpClient(launched.wsUrl);
    await cdp.connect();

    const { targetId } = await cdp.send("Target.createTarget", { url: "about:blank" });
    const { sessionId } = await cdp.send("Target.attachToTarget", { targetId, flatten: true });

    await cdp.send("Page.enable", {}, sessionId);
    await cdp.send("Runtime.enable", {}, sessionId);
    await cdp.send("Log.enable", {}, sessionId);

    cdp.on("Runtime.consoleAPICalled", (params, sid) => {
      if (sid !== sessionId) return;
      if (params.type === "error") {
        const text = (params.args || []).map((a) => a.value ?? a.description ?? "").join(" ").trim();
        consoleErrors.push(text || "console.error");
      }
    });
    cdp.on("Runtime.exceptionThrown", (params, sid) => {
      if (sid !== sessionId) return;
      const details = params.exceptionDetails || {};
      pageErrors.push(details.exception?.description || details.text || "uncaught page exception");
    });
    cdp.on("Log.entryAdded", (params, sid) => {
      if (sid !== sessionId) return;
      const e = params.entry || {};
      if (e.level === "error") {
        consoleErrors.push(`${e.source || "browser"}: ${e.text || "error"}`);
      }
    });

    const targetUrl = `http://127.0.0.1:${port}/index.html?selftest=${encodeURIComponent(opts.selftest)}&backend=${encodeURIComponent(opts.backend)}`;
    await cdp.send("Page.navigate", { url: targetUrl }, sessionId);

    const deadline = Date.now() + opts.timeoutMs;
    let report = null;
    while (Date.now() < deadline) {
      const evalRes = await cdp.send("Runtime.evaluate", {
        expression: `(() => {
          if (window.__zulvoxSelfTestReport) return JSON.stringify(window.__zulvoxSelfTestReport);
          const st = document.getElementById("status-line");
          if (st && st.className === "err") return JSON.stringify({ __bootError: st.textContent });
          return null;
        })()`,
        returnByValue: true,
      }, sessionId);
      const raw = evalRes?.result?.value;
      if (raw) {
        const parsed = JSON.parse(raw);
        if (parsed.__bootError) {
          throw new Error(`Web player boot error: ${parsed.__bootError}`);
        }
        report = parsed;
        break;
      }
      await new Promise((r) => setTimeout(r, 80));
    }

    if (!report) {
      throw new Error(`Timed out after ${opts.timeoutMs}ms waiting for window.__zulvoxSelfTestReport`);
    }

    let screenshotBytes = 0;
    if (opts.screenshot) {
      const shot = await cdp.send("Page.captureScreenshot", { format: "png" }, sessionId);
      const buf = Buffer.from(shot.data || "", "base64");
      fs.mkdirSync(path.dirname(path.resolve(opts.screenshot)), { recursive: true });
      fs.writeFileSync(opts.screenshot, buf);
      screenshotBytes = buf.length;
    }

    if (consoleErrors.length > 0) failures.push(`consoleErrors: ${consoleErrors.join(" | ")}`);
    if (pageErrors.length > 0) failures.push(`pageErrors: ${pageErrors.join(" | ")}`);
    if (!report.canvasNonEmpty) failures.push("canvasNonEmpty is false");
    if (!Array.isArray(report.scenarios) || report.scenarios.length === 0) failures.push("no scenarios executed in browser");
    if (!(report.totalAssertionsChecked > 0)) failures.push("totalAssertionsChecked is 0");
    if (!report.ok || !report.allPassed) {
      for (const f of report.failures || []) failures.push(f);
    }

    const ok = failures.length === 0;
    const out = {
      ok,
      browserPath,
      requestedBackend: opts.backend,
      backend: report.backend || "none",
      adapter: report.adapter || "none",
      physicsTier: report.physicsTier || "web-js-approx",
      canvasWidth: report.canvasWidth || 0,
      canvasHeight: report.canvasHeight || 0,
      canvasNonEmpty: Boolean(report.canvasNonEmpty),
      renderedFrames: report.renderedFrames || 0,
      scenarios: report.scenarios || [],
      totalAssertionsChecked: report.totalAssertionsChecked || 0,
      totalAssertionsPassed: report.totalAssertionsPassed || 0,
      consoleErrors,
      pageErrors,
      screenshotBytes,
      failures,
      durationMs: Date.now() - started,
    };

    console.log(JSON.stringify(out, null, 2));
    try { await cdp.send("Browser.close"); } catch (_) {}
    process.exitCode = ok ? 0 : 1;
  } finally {
    if (cdp) cdp.close();
    if (proc) {
      try { proc.kill("SIGKILL"); } catch (_) {}
    }
    try { server.close(); } catch (_) {}
    try { fs.rmSync(userDataDir, { recursive: true, force: true }); } catch (_) {}
  }
}

run().catch((err) => {
  console.log(JSON.stringify({
    ok: false,
    error: String(err?.message || err),
    failures: [String(err?.message || err)],
  }, null, 2));
  process.exit(1);
});
