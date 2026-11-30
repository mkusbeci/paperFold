"""Screen-recorded tutorial videos of the paperFold GUI (what a user sees, driven like a user).

    uv pip install playwright                     # once (uses the installed Chrome, no browser download)
    .venv/Scripts/paperfold-gui --port 5000       # the GUI must be running
    .venv/Scripts/python scripts/tutorial_videos.py [--only 1 2] [--out <dir>]

Playwright drives the real GUI in headless Chrome (GPU WebGL); frames are captured with the DevTools screencast
(30 fps, JPEG) and encoded with ffmpeg.  An injected overlay draws the mouse cursor, click rings, captions,
highlights and title cards.  Waits for the server (folding, aero tables, flights) are shown with a "computing"
badge and time-compressed in the video (they are real, only shortened).

Videos: 0 GUI tour, 1 design & fold, 2 analyse (aero & aeroelastics), 3 fly; plus all four joined.
"""
from __future__ import annotations

import argparse
import base64
import json
import re
import shutil
import subprocess
import time
import urllib.request
from contextlib import contextmanager
from pathlib import Path

from playwright.sync_api import sync_playwright

BASE = "http://127.0.0.1:5000"
OUT = Path(r"C:\Users\mkusb\OneDrive\paperFold\tutorials")
TMP = Path(__file__).resolve().parents[1] / "data" / "tutorial_frames"
VIEW = {"width": 1600, "height": 900}
DSF = 1.2                                   # -> 1920 x 1080 frames, UI text 20 % larger than on a 1080p screen
FPS = 30

OVERLAY_JS = r"""
(() => {
  if (window.__tv) return;
  const css = `
  #tvCur{position:fixed;left:0;top:0;width:26px;height:26px;z-index:100000;pointer-events:none;transform:translate(-4px,-3px);filter:drop-shadow(0 2px 3px rgba(0,0,0,.65))}
  #tvRing{position:fixed;left:0;top:0;width:44px;height:44px;margin:-22px 0 0 -22px;border-radius:50%;border:3px solid #ffb547;z-index:99999;pointer-events:none;opacity:0}
  #tvRing.go{animation:tvring .5s ease-out}
  @keyframes tvring{from{opacity:1;transform:scale(.3)}to{opacity:0;transform:scale(1.4)}}
  #tvCap{position:fixed;left:50%;bottom:22px;transform:translateX(-50%);width:max-content;max-width:1150px;padding:13px 22px;background:rgba(8,12,18,.92);
         color:#f3f6f9;font:500 20px/1.42 'Segoe UI',sans-serif;border-left:5px solid #ffb547;border-radius:8px;z-index:99998;
         box-shadow:0 6px 26px rgba(0,0,0,.55);opacity:0;transition:opacity .3s}
  #tvCap b{color:#ffb547;font-weight:600} #tvCap code{background:#1b2530;padding:1px 6px;border-radius:4px;font-size:18px}
  #tvBadge{position:fixed;top:64px;left:50%;transform:translateX(-50%);padding:7px 16px;background:#ffb547;color:#111;font:600 16px 'Segoe UI',sans-serif;
           border-radius:18px;z-index:99998;opacity:0;transition:opacity .2s;box-shadow:0 4px 14px rgba(0,0,0,.4)}
  #tvHi{position:fixed;border:3px solid #ffb547;border-radius:10px;z-index:99990;pointer-events:none;opacity:0;
        transition:left .45s,top .45s,width .45s,height .45s,opacity .35s;box-shadow:0 0 0 4000px rgba(0,0,0,.0),0 0 18px rgba(255,181,71,.8)}
  #tvHi.dim{box-shadow:0 0 0 4000px rgba(0,0,0,.42),0 0 18px rgba(255,181,71,.8)}
  #tvCard{position:fixed;inset:0;background:radial-gradient(circle at 50% 40%,#1a2736,#05080c 75%);display:flex;flex-direction:column;
          align-items:center;justify-content:center;z-index:100001;opacity:0;transition:opacity .6s;pointer-events:none;color:#fff;font-family:'Segoe UI',sans-serif}
  #tvCard .k{color:#ffb547;font-size:20px;letter-spacing:.25em;text-transform:uppercase}
  #tvCard h1{font-size:52px;margin:14px 0 14px;font-weight:600}
  #tvCard p{font-size:23px;color:#b8c4d0;max-width:1050px;text-align:center;line-height:1.5;margin:4px}
  #tvCard .logo{font-size:30px;font-weight:700;margin-bottom:26px} #tvCard .logo span{color:#ffb547}
  #tvSel{position:fixed;z-index:99995;background:#111821;border:1px solid #3a4a5c;border-radius:6px;padding:4px 0;font:15px 'Segoe UI',sans-serif;color:#dfe7ef;
         box-shadow:0 8px 24px rgba(0,0,0,.6)}
  #tvSel div{padding:4px 14px} #tvSel div.on{background:#2b6cb0;color:#fff}`;
  const init = () => {
    if (document.getElementById("tvCur")) return;
    const st = document.createElement("style"); st.textContent = css; document.head.appendChild(st);
    const add = (id, html = "") => { const d = document.createElement("div"); d.id = id; d.innerHTML = html; document.body.appendChild(d); return d; };
    const cur = add("tvCur", `<svg viewBox="0 0 24 24" width="26" height="26"><path d="M3 2 L3 20 L8 15.5 L11.5 22.5 L14.6 21 L11.2 14 L18 14 Z" fill="#fff" stroke="#111" stroke-width="1.4" stroke-linejoin="round"/></svg>`);
    const ring = add("tvRing"); add("tvCap"); add("tvBadge"); add("tvHi"); add("tvCard");
    const p = JSON.parse(sessionStorage.getItem("tvpos") || "[800,450]");
    cur.style.left = p[0] + "px"; cur.style.top = p[1] + "px";
    window.addEventListener("mousemove", e => { cur.style.left = e.clientX + "px"; cur.style.top = e.clientY + "px";
      sessionStorage.setItem("tvpos", JSON.stringify([e.clientX, e.clientY])); }, true);
    window.addEventListener("mousedown", e => { ring.style.left = e.clientX + "px"; ring.style.top = e.clientY + "px";
      ring.classList.remove("go"); void ring.offsetWidth; ring.classList.add("go"); }, true);
  };
  const rectOf = (t) => {
    if (typeof t !== "string") return t;
    const els = [...document.querySelectorAll(t)];
    if (!els.length) return null;
    const r = els.map(e => e.getBoundingClientRect());
    return { x: Math.min(...r.map(a => a.left)), y: Math.min(...r.map(a => a.top)),
             x2: Math.max(...r.map(a => a.right)), y2: Math.max(...r.map(a => a.bottom)) };
  };
  window.__tv = {
    cap(html) { const c = document.getElementById("tvCap"); if (!html) { c.style.opacity = 0; return; } c.innerHTML = html; c.style.opacity = 1; },
    badge(t) { const b = document.getElementById("tvBadge"); if (t) { b.textContent = t; b.style.opacity = 1; } else b.style.opacity = 0; },
    hi(t, dim = false, pad = 6) {
      const h = document.getElementById("tvHi"); const r = rectOf(t);
      if (!r) { h.style.opacity = 0; return; }
      Object.assign(h.style, { left: (r.x - pad) + "px", top: (r.y - pad) + "px", width: (r.x2 - r.x + 2 * pad) + "px", height: (r.y2 - r.y + 2 * pad) + "px", opacity: 1 });
      h.classList.toggle("dim", dim);
    },
    hiKV(container, label, dim = false) {     // a label/value row of a .kv grid
      const c = document.querySelector(container); if (!c) return;
      const k = [...c.children].find(e => e.textContent.trim() === label); if (!k) return;
      const a = k.getBoundingClientRect(), b = k.nextElementSibling.getBoundingClientRect();
      this.hi({ x: a.left, y: Math.min(a.top, b.top), x2: b.right, y2: Math.max(a.bottom, b.bottom) }, dim, 4);
    },
    hiOff() { document.getElementById("tvHi").style.opacity = 0; },
    card(k, title, sub) {
      const c = document.getElementById("tvCard");
      if (!title) { c.style.opacity = 0; return; }
      c.innerHTML = `<div class="logo"><span>✈</span> paperFold</div><div class="k">${k}</div><h1>${title}</h1>` + (sub || []).map(s => `<p>${s}</p>`).join("");
      c.style.opacity = 1;
    },
    fakeSelect(sel, value) {
      const s = document.querySelector(sel), r = s.getBoundingClientRect();
      const d = document.createElement("div"); d.id = "tvSel";
      d.innerHTML = [...s.options].map(o => `<div class="${(o.value || o.text) === value ? "on" : ""}">${o.text}</div>`).join("");
      Object.assign(d.style, { left: r.left + "px", top: (r.bottom + 2) + "px", minWidth: r.width + "px" });
      document.body.appendChild(d);
    },
    fakeSelectOff() { const d = document.getElementById("tvSel"); if (d) d.remove(); },
  };
  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", init); else init();
})();
"""


def _plain(html: str) -> str:
    return re.sub(r"<[^>]+>", "", html)


class Director:
    def __init__(self, browser, name: str):
        self.name = name
        self.ctx = browser.new_context(viewport=VIEW, device_scale_factor=DSF)
        self.ctx.add_init_script(OVERLAY_JS)
        self.page = self.ctx.new_page()
        self.fdir = TMP / name
        shutil.rmtree(self.fdir, ignore_errors=True)
        self.fdir.mkdir(parents=True)
        self.frames: list[tuple[float, Path]] = []
        self.fast: list[tuple[float, float]] = []
        self.pos = (800.0, 450.0)
        self.cdp = None
        self.t_end = None
        self._cap_until = 0.0

    # ------------------------------------------------------------------ capture
    def _frame(self, e):
        p = self.fdir / f"{len(self.frames):06d}.jpg"
        p.write_bytes(base64.b64decode(e["data"]))
        self.frames.append((e["metadata"]["timestamp"], p))
        try:
            self.cdp.send("Page.screencastFrameAck", {"sessionId": e["sessionId"]})
        except Exception:
            pass

    def start(self):
        if self.cdp is None:
            self.cdp = self.ctx.new_cdp_session(self.page)
            self.cdp.on("Page.screencastFrame", self._frame)
        try:                                               # (keeps running across same-tab navigations)
            self.cdp.send("Page.startScreencast", {"format": "jpeg", "quality": 90, "maxWidth": 1920, "maxHeight": 1080,
                                                   "everyNthFrame": 2})
        except Exception as e:
            if "already active" not in str(e):
                raise

    def stop(self):
        self.wait(0.3)
        self.cdp.send("Page.stopScreencast")
        self.t_end = time.time()

    # ------------------------------------------------------------------ helpers
    def js(self, code: str, *args):
        return self.page.evaluate(code, *args) if args else self.page.evaluate(code)

    def wait(self, s: float):
        self.page.wait_for_timeout(int(1000 * s))

    def goto(self, path: str, ready: str | None = None):
        self.page.goto(BASE + path)
        if ready:
            self.page.wait_for_function(ready, timeout=180000)
        self.start()                                       # (re)start the screencast on the new document

    def cap(self, html: str | None, extra: float = 0.0):
        """Show a caption; ``hold()`` later waits until it has been readable long enough."""
        self.js("t => __tv.cap(t)", html or "")
        n = len(_plain(html or "").split())
        self._cap_until = time.time() + (1.4 + 0.34 * n + extra if html else 0)

    def hold(self, minimum: float = 0.0):
        rest = max(self._cap_until - time.time(), minimum)
        if rest > 0:
            self.wait(rest)

    def say(self, html: str, extra: float = 0.0):
        self.cap(html, extra)
        self.hold()

    def hi(self, target, dim=False, pad=6):
        self.js("([t, d, p]) => __tv.hi(t, d, p)", [target, dim, pad])

    def hi_kv(self, container, label, dim=False):
        self.js("([c, l, d]) => __tv.hiKV(c, l, d)", [container, label, dim])

    def hi_off(self):
        self.js("() => __tv.hiOff()")

    def card(self, kicker, title, sub, secs=5.0):
        self.js("([k, t, s]) => __tv.card(k, t, s)", [kicker, title, sub])
        self.wait(secs)
        self.js("() => __tv.card('', '', [])")
        self.wait(0.7)

    @contextmanager
    def busy(self, label="computing"):
        self.js("t => __tv.badge(t)", f"⏩  {label}")
        t0 = time.time()
        try:
            yield
        finally:
            t1 = time.time()
            self.wait(0.4)
            self.js("() => __tv.badge(null)")
            if t1 - t0 > 1.5:
                self.fast.append((t0, t1))

    # ------------------------------------------------------------------ mouse
    def move(self, x, y, dur=0.7):
        x0, y0 = self.pos
        n = max(2, int(dur * 50))
        for i in range(1, n + 1):
            s = i / n
            e = s * s * (3 - 2 * s)
            self.page.mouse.move(x0 + (x - x0) * e, y0 + (y - y0) * e)
            self.page.wait_for_timeout(20)
        self.pos = (x, y)

    def box(self, sel):
        b = self.page.locator(sel).first.bounding_box()
        if b is None:
            raise RuntimeError(f"not visible: {sel}")
        return b

    def to(self, sel, dur=0.7, dx=0.5, dy=0.5):
        b = self.box(sel)
        self.move(b["x"] + dx * b["width"], b["y"] + dy * b["height"], dur)

    def click(self, sel, dur=0.7, pause=0.35):
        self.to(sel, dur)
        self.wait(0.15)
        self.page.mouse.down()
        self.page.wait_for_timeout(90)
        self.page.mouse.up()
        self.wait(pause)

    def slider(self, sel, value, dur=1.0, exact=False):
        loc = self.page.locator(sel).first
        b = loc.bounding_box()
        lo, hi, cur = loc.evaluate("e => [Number(e.min), Number(e.max), Number(e.value)]")
        th = 16.0
        X = lambda v: b["x"] + th / 2 + (v - lo) / (hi - lo) * (b["width"] - th)
        y = b["y"] + b["height"] / 2
        self.move(X(cur), y, 0.6)
        self.page.mouse.down()
        n = max(2, int(dur * 50))
        for i in range(1, n + 1):
            s = i / n
            e = s * s * (3 - 2 * s)
            self.page.mouse.move(X(cur) + (X(value) - X(cur)) * e, y)
            self.page.wait_for_timeout(20)
        self.page.mouse.up()
        self.pos = (X(value), y)
        if exact:
            for _ in range(20):
                v, st = loc.evaluate("e => [Number(e.value), Number(e.step) || 1]")
                if abs(v - value) < st / 2:
                    break
                self.page.keyboard.press("ArrowRight" if v < value else "ArrowLeft")
                self.wait(0.05)
        self.wait(0.2)

    def select(self, sel, value, label=None):
        self.click(sel, pause=0.1)
        self.js("([s, v]) => __tv.fakeSelect(s, v)", [sel, label or value])
        self.wait(0.9)
        self.js("() => __tv.fakeSelectOff()")
        self.page.select_option(sel, value)
        self.wait(0.2)

    def orbit(self, sel="#viewer", dx=260, dy=40, dur=2.5):
        b = self.box(sel)
        cx, cy = b["x"] + b["width"] * 0.5, b["y"] + b["height"] * 0.5
        self.move(cx, cy, 0.6)
        self.page.mouse.down()
        n = int(dur * 50)
        import math
        for i in range(1, n + 1):
            s = i / n
            self.page.mouse.move(cx + dx * math.sin(math.pi * s), cy + dy * math.sin(2 * math.pi * s))
            self.page.wait_for_timeout(20)
        self.page.mouse.up()
        self.pos = (cx, cy)

    def zoom(self, dy, dur=1.0):
        """Mouse wheel at the cursor (zooms a 3D viewer under it)."""
        n = max(1, int(dur * 25))
        for _ in range(n):
            self.page.mouse.wheel(0, dy / n)
            self.page.wait_for_timeout(40)

    def scroll(self, dy, dur=1.0, el=None):
        """Smooth page (or element) scroll - the wheel over a 3D viewer would zoom it instead."""
        self.js("([dy, el]) => (el ? document.querySelector(el) : window).scrollBy({top: dy, behavior: 'smooth'})", [dy, el])
        self.wait(max(dur, 0.8))

    def text(self, sel):
        return self.page.locator(sel).first.inner_text()

    def kv(self, container, label):
        return self.js("([c, l]) => { const k = [...document.querySelector(c).children].find(e => e.textContent.trim() === l);"
                       " return k ? k.nextElementSibling.textContent.trim() : ''; }", [container, label])

    def api_wait(self, part, timeout=300000):
        return self.page.expect_response(lambda r: part in r.url, timeout=timeout)

    # ------------------------------------------------------------------ encode
    def encode(self, out: Path):
        fr = sorted(self.frames)
        t0, t_end = fr[0][0], self.t_end
        fast = sorted((a, b) for a, b in self.fast if b > t0)

        def remap(t):
            o, last = 0.0, t0
            for a, b in fast:
                if t <= a:
                    break
                o += a - last
                L = b - a
                Lp = min(L, 1.0 + (L - 1.0) / 8.0)
                o += Lp * (min(t, b) - a) / L
                last = b
                if t < b:
                    return o
            return o + (t - last)

        m = [remap(t) for t, _ in fr]
        total = remap(t_end)
        cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "image2pipe", "-framerate", str(FPS), "-c:v", "mjpeg", "-i", "-",
               "-vf", "scale=1920:1080:flags=lanczos,format=yuv420p", "-c:v", "libx264", "-preset", "medium", "-crf", "18",
               "-movflags", "+faststart", str(out)]
        p = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        j, cache = 0, (None, b"")
        for k in range(int(total * FPS)):
            t = k / FPS
            while j + 1 < len(fr) and m[j + 1] <= t:
                j += 1
            if cache[0] != j:
                cache = (j, fr[j][1].read_bytes())
            p.stdin.write(cache[1])
        p.stdin.close()
        p.wait()
        shutil.rmtree(self.fdir, ignore_errors=True)
        return total

    def close(self):
        self.ctx.close()


# ====================================================================== the videos
DES_READY = "() => (document.getElementById('ovl')||{}).textContent.includes('built in')"
AERO_READY = ("() => (document.getElementById('ovl')||{}).textContent.includes('panels') && "
              "!(document.getElementById('polarInfo')||{textContent:'computing'}).textContent.includes('computing')")
FLY_READY = "() => (document.getElementById('stats')||{}).textContent.includes('distance')"


def v0_tour(d: Director):
    d.goto("/", "() => document.getElementById('sDesigns') && document.getElementById('sDesigns').textContent !== '–'")
    d.wait(0.5)
    d.card("GUI tour", "paperFold in the browser",
           ["Design → fold → aerodynamics & aeroelastics → CFD → flight,", "all from one sheet of A4 paper (≤ 3 cuts, no glue)."])
    d.cap("Start the GUI with <code>uv run paperfold-gui</code> and open <code>http://127.0.0.1:5000</code>. "
          "The <b>Workflow</b> page shows the whole pipeline.")
    d.hi(".flow", dim=True)
    d.hold()
    for i, txt in enumerate(["<b>1 Requirements</b>: one A4 sheet, at most three straight cuts, no glue.",
                             "<b>2 Design &amp; fold</b>: parametric fold sequences, 3D model, template – and how many designs are in the database.",
                             "<b>3 Model setup</b>: vortex-lattice aerodynamics, a shell model of the paper, static aeroelasticity, RANS CFD.",
                             "<b>4 Simulation &amp; training</b>: CFD runs and the surrogate model trained on them.",
                             "<b>5 Flight</b>: 6-DOF flight simulation with wind and gusts; every flight is logged."]):
        d.hi(f".flow .card:nth-of-type({i + 1})", dim=True)
        d.to(f".flow .card:nth-of-type({i + 1}) h2", 0.6)
        d.say(txt)
    d.hi(".topbar nav", dim=False)
    d.to(".topbar nav a:nth-child(2)", 0.8)
    d.say("The pages follow the same order: <b>Design &amp; Fold → Aero → CFD &amp; Surrogate → Flight</b>, plus the docs.")
    d.hi("#currentDesign")
    d.to("#currentDesign")
    d.say("All pages work on the <b>current design</b> shown at the top right: design it once, then analyse and fly it.")
    d.hi_off()
    d.move(800, 600)
    d.cap("Below: background jobs, the latest flights and how the models fit together.")
    d.scroll(700, 1.5)
    d.hold(1.5)
    d.scroll(500, 1.2)
    d.say("Fold sequence → 3D sheet mesh → shell structure and vortex lattice → deformed (aeroelastic) shape → "
          "RANS CFD and surrogate → 6-DOF flight.", 1.5)
    d.scroll(-1400, 1.0)
    d.click(".topbar nav a:nth-child(4)")
    d.page.wait_for_function("() => document.querySelectorAll('#runs tr, table tr').length > 3", timeout=60000)
    d.start()
    d.wait(1.0)
    d.say("<b>CFD &amp; Surrogate</b>: queue and run OpenFOAM RANS cases (needs OpenFOAM in WSL – tutorial 7), "
          "train the surrogate and check its cross-validation.")
    d.move(1000, 600)
    d.cap("Every CFD run is in the database: angle of attack, speed, cells, and lift / drag / pitching moment "
          "from the fast model next to RANS.")
    d.scroll(450, 1.2)
    d.hi("#runs", dim=True)
    d.scroll(500, 1.5, el="#runs")
    d.hold()
    d.hi_off()
    d.scroll(-500, 0.8, el="#runs")
    d.scroll(-450, 0.8)
    d.click(".topbar nav a:nth-child(6)")
    d.page.wait_for_load_state("load")
    d.start()
    d.wait(1.0)
    d.say("<b>Docs</b>: the README, the user guide and seven tutorials – the same files as on GitHub.")
    d.click(".panel a[href='/docs/USER_GUIDE']")
    d.page.wait_for_load_state("load")
    d.start()
    d.wait(1.0)
    d.move(1000, 600)
    d.cap("The <b>user guide</b>: installation, concepts, a tour of every page and a command-line cheat sheet.")
    d.scroll(900, 2.5)
    d.hold()
    d.click(".panel a[href='/docs/tutorials/01_create_a_design']")
    d.page.wait_for_load_state("load")
    d.start()
    d.wait(1.0)
    d.move(1000, 600)
    d.say("Each tutorial comes with a runnable script in <code>examples/</code> – from building a design to optimising "
          "it and running CFD.")
    d.cap(None)
    d.card("Next", "Tutorial videos 1 – 3",
           ["1 · Design &amp; fold &nbsp;·&nbsp; 2 · Analyse &nbsp;·&nbsp; 3 · Fly"], 4.0)


def v1_design(d: Director):
    d.goto("/design?preset=arrow", DES_READY)
    d.wait(0.8)
    d.card("Tutorial 1 of 3", "Design &amp; fold",
           ["Build a paper airplane from one A4 sheet, watch it fold,", "change it, and print the template."])
    d.cap("The <b>Design &amp; Fold</b> page. Left: the fold parameters.")
    d.hi("main .grid > .panel:nth-of-type(1)", dim=True)
    d.hold()
    d.hi("#viewer", dim=True)
    d.say("Middle: the folded airplane in 3D – cream is the front of the sheet, blue the back.")
    d.hi("main .grid > .panel:nth-of-type(3)", dim=True)
    d.say("Right: mass, centre of gravity, wing area, stiffness – and the crease pattern.")
    d.hi_off()
    d.cap("We start from the preset <b>arrow</b>: a classic dart with a small up-elevator.")
    d.to("#preset")
    d.hold()
    d.cap("Drag in the viewer to orbit, scroll to zoom. The red dot is the centre of gravity.")
    d.orbit(dx=280, dy=50, dur=3.0)
    b = d.box("#viewer")
    d.move(b["x"] + b["width"] / 2, b["y"] + b["height"] / 2, 0.3)
    d.zoom(-500, 1.2)
    d.wait(0.6)
    d.zoom(400, 1.0)
    d.hold()
    d.click("#mFold")
    d.cap("<b>Fold sequence</b> replays the folding step by step – the same steps you make with the sheet.")
    d.click("#btnPlay")
    nf = int(d.js("() => Number(document.getElementById('timeline').max)"))
    t_anim = 1.4 * nf
    d.wait(t_anim * 0.45)
    d.cap("Each step is a valley or mountain fold along a straight line. The label shows the current step.")
    d.hi("#stepLbl")
    d.wait(t_anim * 0.55 + 0.8)
    d.hi_off()
    d.cap("The last phase opens the wings, sets the dihedral and bends the elevators up.")
    d.hold()
    d.move(800, 700)
    d.scroll(620, 1.5)
    d.wait(0.4)
    d.cap("Below: the <b>folding instructions</b>, generated from the fold sequence. Click a step to jump to it in 3D.")
    d.click(".steps .step:nth-child(3)")
    d.wait(1.4)
    d.click(".steps .step:nth-child(6)")
    d.hold(1.5)
    d.move(800, 400)
    d.scroll(-620, 1.2)
    d.click("#mFinal")
    d.cap("Change a parameter: drag a slider and release – the sheet is folded again and everything updates.")
    d.hi("#params", dim=True)
    d.hold()
    d.hi_off()
    sl = lambda name: f"#params .param:has(span:text-is('{name}')) input"
    d.cap("<b>dihedral</b>: the wings open into a shallow V – more roll stability.")
    with d.busy("folding"), d.api_wait("/api/design/build"):
        d.slider(sl("dihedral"), 10.0, 1.2)
    d.hold()
    d.cap("<b>winglet</b>: the wing tips fold up. Watch the properties and the crease pattern on the right.")
    with d.busy("folding"), d.api_wait("/api/design/build"):
        d.slider(sl("winglet"), 0.012, 1.2)
    d.hi("main .grid > .panel:nth-of-type(3)", dim=False)
    d.hold()
    d.hi_off()
    d.orbit(dx=-240, dy=30, dur=2.5)
    d.say("Fold families change how the nose is made. <b>lock</b> is the Nakamura lock: the tip folds back over the "
          "corner flaps and locks them – a blunt, sturdy nose.")
    with d.busy("folding"), d.api_wait("/api/design/build"):
        d.select("#params .param select", "lock")
    d.wait(0.8)
    d.click("#mFold")
    d.click("#btnPlay")
    nf = int(d.js("() => Number(document.getElementById('timeline').max)"))
    d.cap("The lock family has its own parameters: how far the tip drops, the lock angle and gap.")
    d.wait(1.4 * nf + 0.8)
    d.hold()
    d.cap("The preset <b>champion</b> is the winner of the published study: a Nakamura lock with 15° elevators, "
          "accepted on its own RANS CFD data.")
    with d.busy("folding"), d.api_wait("/api/design/build"):
        d.select("#preset", "champion")
    d.click("#mFinal")
    d.orbit(dx=300, dy=60, dur=3.0)
    d.hold()
    d.hi("#pattern", dim=True)
    d.say("The <b>crease pattern</b> is the template: blue dashed = valley fold, red dash-dot = mountain fold, "
          "black = cuts (here the two elevator slits).")
    d.hi("#btnPrint")
    d.to("#btnPrint")
    d.say("<b>🖨 print A4 template</b> prints it at true scale. From the command line: "
          "<code>python -m paperfold.export --preset champion</code> writes a PDF with instructions.")
    d.hi_off()
    d.cap("Name the design and <b>save</b> it. The Aero and Flight pages use this current design.")
    d.click("#dname")
    d.page.locator("#dname").select_text()
    d.page.keyboard.type("my_champion", delay=90)
    d.click("#btnSave")
    d.hold(2.0)
    d.hi("main .grid > .panel:nth-of-type(1) .row:last-child a")
    d.to("main .grid > .panel:nth-of-type(1) .row:last-child a.btn")
    d.say("Next: <b>Analyse ➜</b> – the aerodynamics and aeroelastics of this design.")
    d.hi_off()
    d.cap(None)
    d.card("Next", "Tutorial 2 · Analyse", ["Lift, drag, stability and wing bending of the champion.",
                                             "Script version: docs/tutorials/01_create_a_design.md"], 4.0)


def v2_aero(d: Director):
    d.goto("/aero?preset=champion", AERO_READY)
    d.wait(1.0)
    d.card("Tutorial 2 of 3", "Analyse: aerodynamics &amp; aeroelastics",
           ["Lift, drag, pitching moment and stability of the folded paper –", "including how the wings bend in flight."])
    d.hi("#viewer", dim=True)
    d.say("The <b>Aero</b> page solves a vortex lattice on the folded surfaces, coupled with the bending modes "
          "of the paper (static aeroelasticity).")
    d.say("Colours = pressure jump ΔCp across the sheet (red: lift). Teal lines are streamlines, the blue arrow is the "
          "flow, the orange arrow the aerodynamic force.")
    d.hi_off()
    d.cap("Orbit to look under the wing …")
    d.orbit(dx=-300, dy=-90, dur=3.5)
    d.hold()
    d.hi("#coef", dim=True)
    d.say("The coefficients at this angle of attack: lift CL, drag CD, L/D, and the pitching moment Cm about the "
          "centre of gravity.")
    d.hi_kv("#coef", "x CG / CP / NP", dim=True)
    d.say("CG, centre of pressure and <b>neutral point</b> (red, yellow and green dots in 3D). Neutral point behind "
          "the CG = statically stable.")
    d.hi_off()
    d.cap("Angle of attack <b>8° → 14°</b>: more lift and more load on the paper.")
    with d.busy("solving"), d.api_wait("/api/aero/field"):
        d.slider("#alpha", 14.0, 1.2, exact=True)
    d.hold()
    d.hi("#cCL", dim=True)
    d.say("Polars over α: rigid lattice (grey dashed), elastic (blue), and <b>RANS CFD</b> of this exact design "
          "from the database (red dots). The white line marks the current α.")
    d.hi("#cCm", dim=True)
    d.say("Cm about the CG falls as α grows – the airplane pitches back to its trim angle where Cm = 0.")
    d.hi("#stab", dim=True)
    margin = d.text("#stab").split(":")[1].split("%")[0].strip()
    d.say(f"<b>Static margin {margin} %</b> of the mean chord. The study requires at least 3 % (at 5 and 6.5 m/s).")
    d.hi_off()
    d.cap("Untick <b>surrogate</b> to hide the Gaussian-process correction (the study uses it only to choose new CFD cases).")
    with d.busy("solving"), d.api_wait("/api/aero/sweep"):
        d.click("#surr")
    d.hold()
    d.cap("<b>Deformation scale 5×</b> exaggerates the bending: the wing tips bend up under the load.")
    with d.busy("solving"), d.api_wait("/api/aero/field"):
        d.slider("#exag", 5.0, 1.0, exact=True)
    d.orbit(dx=260, dy=-40, dur=3.0)
    d.hold()
    d.hi_kv("#coef", "max deflection")
    defl0 = d.kv("#coef", "max deflection")
    d.cap("Back to α = 8°, then <b>airspeed 5 → 9 m/s</b>: the load grows with the speed squared.")
    with d.busy("solving"), d.api_wait("/api/aero/field"):
        d.slider("#alpha", 8.0, 0.9, exact=True)
    defl0 = d.kv("#coef", "max deflection")
    with d.busy("solving"), d.api_wait("/api/aero/field"):
        d.slider("#V", 9.0, 1.0, exact=True)
    d.hold()
    d.hi_kv("#coef", "max deflection")
    defl = d.kv("#coef", "max deflection")
    d.say(f"Maximum wing deflection <b>{defl0} → {defl}</b>. The study rejects designs whose wings diverge "
          "(bend without limit) below 12 m/s.")
    d.hi_off()
    d.cap("Untick <b>aeroelastic</b> to compare with the rigid paper.")
    with d.busy("solving"), d.api_wait("/api/aero/field"):
        d.click("#elastic")
    d.hold(2.0)
    with d.busy("solving"), d.api_wait("/api/aero/field"):
        d.click("#elastic")
    d.cap("Back to 5 m/s and 1×. <b>Sideslip β = 8°</b>: the flow comes from the side – asymmetric load, side force "
          "and yawing moment.")
    with d.busy("solving"), d.api_wait("/api/aero/field"):
        d.slider("#V", 5.0, 0.8, exact=True)
    with d.busy("solving"), d.api_wait("/api/aero/field"):
        d.slider("#exag", 1.0, 0.6, exact=True)
    with d.busy("solving"), d.api_wait("/api/aero/field"):
        d.slider("#beta", 8.0, 1.0, exact=True)
    d.orbit(dx=200, dy=40, dur=2.5)
    d.hold()
    d.hi("#coef > div:nth-child(n+15):nth-child(-n+20)")
    d.say("Side force CY, rolling moment Cl and yawing moment Cn appear – the lateral-directional coefficients the "
          "flight simulation uses.", 0.5)
    d.hi_off()
    d.cap(None)
    d.card("Next", "Tutorial 3 · Fly it", ["Throw the champion, add wind and gusts,", "and fly it on its own RANS data."], 4.0)


def v3_flight(d: Director):
    d.goto("/flight?preset=champion", FLY_READY)
    d.wait(1.0)
    d.card("Tutorial 3 of 3", "Fly it",
           ["A 6-DOF flight simulation of the folded airplane:", "launch, wind, gusts, telemetry – and a flight on RANS data."])
    d.hi("#viewer", dim=True)
    d.say("The <b>Flight</b> page throws the current design and simulates it in six degrees of freedom, "
          "with the elastic aero tables of the Aero page.")
    d.hi_off()
    d.hi("main .grid > .panel:nth-of-type(1) .param:nth-of-type(-n+5)", dim=True)
    d.cap("The <b>standard throw</b> of the study: 6.5 m/s, 3° nose-up, released at 1.8 m.")
    d.slider("#speed", 6.5, 0.9, exact=True)
    d.slider("#pitch", 3.0, 0.9, exact=True)
    d.hold()
    d.hi_off()
    with d.busy("flying"), d.api_wait("/api/flight/run"):
        d.click("#btnFly")
    d.wait(0.3)
    d.cap("The <b>chase</b> camera follows the airplane. The trail is coloured by speed.")
    d.wait(4.5)
    d.hold()
    for cam, txt, secs in (("side", "<b>side</b> view: the flight path – climb, then a steady glide.", 5.5),
                           ("wide", "<b>wide</b>: the whole flight over the distance markers.", 5.5),
                           ("top", "<b>top</b>: does it fly straight?", 3.5)):
        d.cap(txt)
        d.click(f"#cams button[data-c='{cam}']")
        d.wait(secs)
        d.hold()
    d.click("#cams button[data-c='chase']")
    dist = d.kv("#stats", "distance")
    d.hi("#stats", dim=True)
    d.say(f"<b>Statistics</b>: {dist} on the fast model – flight time, glide ratio, angle-of-attack range and the trim "
          "at 5 m/s.")
    d.hi("main .grid > .panel:nth-of-type(3)", dim=True)
    d.say("<b>Telemetry</b>: altitude over distance, airspeed, angle of attack, pitch and roll over time.")
    d.hi_off()
    d.cap("<b>flex × 10</b> exaggerates the wing bending in flight; <b>speed 0.5</b> plays it in slow motion.")
    d.select("#flex", "10")
    d.select("#rate", "0.5")
    d.click("#cams button[data-c='chase']")
    d.page.locator("#scrub").first.evaluate("e => { e.value = 0; e.dispatchEvent(new Event('input')); }")
    d.click("#btnPlay")
    d.wait(6.0)
    d.hold()
    d.select("#flex", "1")
    d.select("#rate", "1")
    d.cap("<b>Weather</b>: wind speed and direction (0° = headwind, 180° = tailwind), updraft and gusts. "
          "Here: a 1.5 m/s tailwind.")
    d.hi("main .grid > .panel:nth-of-type(1) h2:nth-of-type(2)")
    d.slider("#wind", 1.5, 0.9, exact=True)
    d.hi_off()
    with d.busy("flying"), d.api_wait("/api/flight/run"):
        d.click("#btnFly")
    d.click("#cams button[data-c='wide']")
    d.wait(5.0)
    d.hold()
    dist_w = d.kv("#stats", "distance")
    d.hi_kv("#stats", "distance")
    d.say(f"With the tailwind it lands after <b>{dist_w}</b>. Gusts (σ) add turbulence – the study scores every "
          "design with three throws and three gust flights.")
    d.hi_off()
    d.cap("Back to calm air.")
    d.slider("#wind", 0.0, 0.7, exact=True)
    d.hold()
    d.hi("#rans", pad=26)
    d.to("#rans")
    info = d.text("#ransInfo")
    d.say(f"This design has a RANS α-sweep in the database ({info}). <b>fly on RANS data</b> flies it on its own "
          "CFD polar instead of the fast model.")
    d.hi_off()
    with d.busy("flying"), d.api_wait("/api/flight/run"):
        d.click("#rans")
        d.click("#btnFly")
    d.click("#cams button[data-c='side']")
    d.wait(5.5)
    dist_r = d.kv("#stats", "distance")
    d.hi_kv("#stats", "distance")
    d.say(f"On its RANS data the champion flies <b>{dist_r}</b>. The fast model rated it about equal to the classic "
          "arrow; on their RANS data the arrow flies 9.6 m. Every winner is checked with CFD.", 1.0)
    d.hi_kv("#stats", "aero model")
    d.say("The aero model line shows what was flown. Every flight is logged on the Workflow page.")
    d.hi_off()
    d.click("#cams button[data-c='wide']")
    d.wait(3.0)
    d.cap(None)
    d.card("Your turn", "Design → analyse → fly",
           ["Then optimise it: tutorials 4 and 5 score and optimise designs like the study.",
            "github.com/mkusbeci/paperFold · docs/tutorials"], 5.0)


VIDEOS = {0: ("00_gui_tour", v0_tour), 1: ("01_design_and_fold", v1_design), 2: ("02_analyse_aero", v2_aero),
          3: ("03_fly", v3_flight)}


def prewarm():
    """Build the designs, fields and tables the videos use once, so the recordings show realistic GUI timing."""
    def post(u, b):
        r = urllib.request.Request(BASE + u, json.dumps(b).encode(), {"Content-Type": "application/json"})
        return json.load(urllib.request.urlopen(r, timeout=900))
    m = json.load(urllib.request.urlopen(BASE + "/api/meta"))["data"]
    for name in ("arrow", "champion"):
        P = m["presets"][name]
        post("/api/design/build", {"params": P})
        post("/api/aero/field", {"params": P, "alpha": 8, "beta": 0, "V": 5})
        post("/api/aero/sweep", {"params": P, "V": 5, "beta": 0, "surrogate": True})
    print("prewarmed", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", type=int, nargs="*")
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--no-join", action="store_true")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    prewarm()
    done = []
    with sync_playwright() as p:
        br = p.chromium.launch(channel="chrome", headless=True)
        for k in (a.only if a.only else sorted(VIDEOS)):
            name, fn = VIDEOS[k]
            d = Director(br, name)
            t = time.time()
            try:
                fn(d)
            finally:
                d.stop()
                out = a.out / f"paperfold_tutorial_{name}.mp4"
                dur = d.encode(out)
                d.close()
            print(f"{out.name}: {dur:.0f} s video, recorded in {time.time() - t:.0f} s", flush=True)
            done.append(out)
        br.close()
    if not a.no_join and not a.only:
        lst = a.out / "_join.txt"
        lst.write_text("".join(f"file '{p.as_posix()}'\n" for p in done))
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", str(lst), "-c", "copy",
                        str(a.out / "paperfold_tutorial_all_in_one.mp4")], check=True)
        lst.unlink()
        print("joined", flush=True)


if __name__ == "__main__":
    main()
