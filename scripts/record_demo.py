"""Record the README demo GIF by driving the running demo in headless Chrome (needs Chrome, and `pip install websockets`).

  python app.py                      # in another terminal
  python scripts/record_demo.py      # writes results/figures/demo.gif
"""

from __future__ import annotations

import asyncio
import base64
import io
import json
import subprocess
import tempfile
import time
import urllib.request
from pathlib import Path

import websockets
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
CHROME = r"C:\Program Files\Google\Chrome\Application\chrome.exe"
URL, PORT = "http://127.0.0.1:7860/?__theme=light", 9377
W, H, OUT_W = 1040, 900, 800
CURSOR = """(() => { const c = document.createElement('div'); c.id = 'cur'; c.style.cssText =
 'position:fixed;z-index:99999;left:900px;top:600px;width:24px;height:24px;pointer-events:none';
 c.innerHTML = '<svg width=24 height=24 viewBox="0 0 24 24"><path d="M4 2v17l4.6-4.3L11.8 22l3-1.3-3.1-7.1H18z" '
 + 'fill="#111" stroke="#fff" stroke-width="1.4"/></svg>'; document.body.append(c); })()"""


class Tab:
    def __init__(self, ws):
        self.ws, self.n, self.frames, self.at = ws, 0, [], (900, 600)

    async def cmd(self, method, **params):
        self.n += 1
        await self.ws.send(json.dumps({"id": self.n, "method": method, "params": params}))
        while True:
            m = json.loads(await self.ws.recv())
            if m.get("id") == self.n:
                if "error" in m:
                    raise RuntimeError(m["error"])
                return m["result"]

    async def js(self, code):
        r = await self.cmd("Runtime.evaluate", expression=code, returnByValue=True)
        if "exceptionDetails" in r:
            raise RuntimeError(r["exceptionDetails"])
        return r["result"].get("value")

    async def wait(self, cond, limit=90):
        end = time.time() + limit
        while not await self.js(cond):
            if time.time() > end:
                raise TimeoutError(cond)
            await asyncio.sleep(0.1)

    async def snap(self, ms):
        r = await self.cmd("Page.captureScreenshot", format="png")
        im = Image.open(io.BytesIO(base64.b64decode(r["data"]))).convert("RGB")
        self.frames.append((im.resize((OUT_W, OUT_W * im.height // im.width), Image.LANCZOS), ms))

    async def move(self, x, y, steps=7):
        x0, y0 = self.at
        for i in range(1, steps + 1):
            t = i / steps
            t = t * t * (3 - 2 * t)
            await self.js(f"cur.style.left='{x0 + (x - x0) * t}px'; cur.style.top='{y0 + (y - y0) * t}px'")
            await self.snap(70)
        self.at = (x, y)

    async def click(self, label):
        box = await self.js(f"(() => {{ const r = [...document.querySelectorAll('button')].find(b => b.innerText"
                            f".includes({label!r})).getBoundingClientRect(); return [r.x + r.width / 2, "
                            "r.y + r.height / 2]; })()")
        await self.move(*box)
        await self.snap(250)
        for t in ("mousePressed", "mouseReleased"):
            await self.cmd("Input.dispatchMouseEvent", type=t, x=box[0], y=box[1], button="left", clickCount=1)

    async def scroll(self, to, steps=14, ms=70):
        a = await self.js("scrollY")
        to = min(to, await self.js("document.documentElement.scrollHeight - innerHeight"))
        for i in range(1, steps + 1):
            t = i / steps
            t = t * t * (3 - 2 * t)
            await self.js(f"scrollTo(0, {a + (to - a) * t})")
            await self.snap(ms)

    async def busy(self, done, ms=160):
        """Frames while the model runs, at real speed."""
        end = time.time() + 90
        while not await self.js(done):
            t = time.time()
            await self.snap(0)
            await asyncio.sleep(max(0, ms / 1000 - (time.time() - t)))
            im, _ = self.frames.pop()
            self.frames.append((im, int(1000 * (time.time() - t))))
            if time.time() > end:
                raise TimeoutError(done)


def maps_src(i=0):
    return f"([...document.querySelectorAll('img')].filter(x => x.naturalWidth > 800)[{i}]?.src || '')"


async def story(t: Tab):
    await t.cmd("Page.enable")
    await t.cmd("Emulation.setDeviceMetricsOverride", width=W, height=H, deviceScaleFactor=1, mobile=False)
    await t.cmd("Page.navigate", url=URL)
    await t.wait(f"document.readyState === 'complete' && {maps_src()} !== ''")
    await asyncio.sleep(2)
    await t.js(CURSOR)
    await t.snap(1800)
    old = await t.js(maps_src())
    await t.click("North India floods")
    await t.busy(f"{maps_src()} !== {old!r} && {maps_src()} !== '' && "
                 "!document.querySelector('.generating, .progress-text')")
    await asyncio.sleep(0.6)
    await t.snap(3000)
    y = await t.js("[...document.querySelectorAll('button')].find(b => b.innerText.includes('Show all 16'))"
                   ".getBoundingClientRect().bottom + scrollY")
    if y > H:
        await t.scroll(y - H + 40, steps=8)
    await t.click("Show all 16")
    await t.busy(f"{maps_src(1)} !== ''")
    await asyncio.sleep(0.5)
    await t.snap(500)
    top = await t.js("[...document.querySelectorAll('img')].filter(x => x.naturalWidth > 800)[1]"
                     ".getBoundingClientRect().top + scrollY")
    await t.scroll(top - 70)
    await t.snap(1500)
    await t.scroll(top + 260)
    await t.snap(1500)
    await t.scroll(0, steps=10)
    await t.snap(1200)


def save(frames):
    # one shared palette without dithering keeps flat colours steady and the file small
    pick = [f for f, _ in frames[::max(1, len(frames) // 8)]]
    sheet = Image.new("RGB", (pick[0].width, pick[0].height * len(pick)))
    for i, f in enumerate(pick):
        sheet.paste(f, (0, i * f.height))
    pal = sheet.quantize(160, method=Image.Quantize.MEDIANCUT)
    q = [f.quantize(palette=pal, dither=Image.Dither.NONE) for f, _ in frames]
    out = ROOT / "results/figures/demo.gif"
    q[0].save(out, save_all=True, append_images=q[1:], duration=[max(20, d) for _, d in frames], loop=0, optimize=True)
    print(f"{out}: {len(q)} frames, {sum(d for _, d in frames) / 1000:.1f} s, {out.stat().st_size / 1e6:.1f} MB")


# ruff: noqa: ASYNC210, ASYNC220, ASYNC251 (a one-user script; blocking is fine)
async def main():
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as prof:
        p = subprocess.Popen([CHROME, "--headless=new", f"--remote-debugging-port={PORT}", f"--user-data-dir={prof}",
                              f"--window-size={W},{H}", "--hide-scrollbars", "--no-first-run", "about:blank"],
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        try:
            for _ in range(60):
                try:
                    tabs = json.load(urllib.request.urlopen(f"http://127.0.0.1:{PORT}/json"))
                    break
                except OSError:
                    time.sleep(0.25)
            url = next(x["webSocketDebuggerUrl"] for x in tabs if x["type"] == "page")
            async with websockets.connect(url, max_size=None) as ws:
                tab = Tab(ws)
                await story(tab)
        finally:
            p.terminate()
            p.wait(10)
    save(tab.frames)


if __name__ == "__main__":
    asyncio.run(main())
