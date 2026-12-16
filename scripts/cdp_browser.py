"""Minimal headless-Chrome driver over the DevTools protocol (uses the installed Chrome and the
`websockets` package; no browser download). Used for documentation screenshots only.

    from cdp_browser import Browser
    with Browser(width=1600, height=1000) as b:
        b.goto("https://example.org"); b.screenshot("out.png")
"""
from __future__ import annotations

import asyncio
import base64
import itertools
import json
import subprocess
import tempfile
import time
import urllib.request
from pathlib import Path

import websockets

CHROME = r"C:\Program Files\Google\Chrome\Application\chrome.exe"


class Browser:
    def __init__(self, width: int = 1600, height: int = 1000, port: int = 9333, scale: float = 1.0) -> None:
        self.width, self.height, self.port, self.scale = width, height, port, scale
        self._ids = itertools.count(1)
        self._loop = asyncio.new_event_loop()

    def __enter__(self) -> "Browser":
        self._profile = tempfile.TemporaryDirectory(prefix="cdp_profile_")
        self._proc = subprocess.Popen([CHROME, "--headless=new", f"--remote-debugging-port={self.port}",
                                       f"--user-data-dir={self._profile.name}", "--no-first-run",
                                       "--no-default-browser-check", "--hide-scrollbars",
                                       f"--window-size={self.width},{self.height}", "about:blank"],
                                      stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        for _ in range(100):
            try:
                tabs = json.load(urllib.request.urlopen(f"http://127.0.0.1:{self.port}/json"))
                page = next(t for t in tabs if t.get("type") == "page")
                break
            except Exception:
                time.sleep(0.2)
        else:
            raise RuntimeError("Chrome did not start")
        self._ws = self._loop.run_until_complete(websockets.connect(page["webSocketDebuggerUrl"], max_size=2**28))
        self.call("Page.enable")
        self.call("Runtime.enable")
        self.call("Emulation.setDeviceMetricsOverride", width=self.width, height=self.height,
                  deviceScaleFactor=self.scale, mobile=False)
        return self

    def __exit__(self, *exc) -> None:
        try:
            self._loop.run_until_complete(self._ws.close())
        finally:
            self._proc.terminate()
            try:
                self._proc.wait(10)
            except Exception:
                self._proc.kill()
            time.sleep(0.5)
            self._profile.cleanup()

    def call(self, method: str, **params):
        async def go():
            i = next(self._ids)
            await self._ws.send(json.dumps({"id": i, "method": method, "params": params}))
            while True:
                msg = json.loads(await self._ws.recv())
                if msg.get("id") == i:
                    if "error" in msg:
                        raise RuntimeError(f"{method}: {msg['error']}")
                    return msg.get("result", {})
        return self._loop.run_until_complete(go())

    def js(self, expr: str):
        r = self.call("Runtime.evaluate", expression=expr, returnByValue=True, awaitPromise=True)
        if "exceptionDetails" in r:
            raise RuntimeError(r["exceptionDetails"].get("exception", {}).get("description", str(r)))
        return r.get("result", {}).get("value")

    def goto(self, url: str, wait_s: float = 4.0) -> None:
        self.call("Page.navigate", url=url)
        time.sleep(wait_s)

    def resize(self, width: int, height: int) -> None:
        self.width, self.height = width, height
        self.call("Emulation.setDeviceMetricsOverride", width=width, height=height,
                  deviceScaleFactor=self.scale, mobile=False)

    def screenshot(self, path: str | Path, clip: dict | None = None) -> None:
        params = {"format": "png", "captureBeyondViewport": clip is not None}
        if clip:
            params["clip"] = {**clip, "scale": 1}
        data = self.call("Page.captureScreenshot", **params)["data"]
        Path(path).write_bytes(base64.b64decode(data))
