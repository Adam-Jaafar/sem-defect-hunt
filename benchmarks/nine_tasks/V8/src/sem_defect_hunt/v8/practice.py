"""Explicit, zero-point practice transport. No scored task, answer or automatic action routes."""

import hashlib, json, math, re, shutil, time
from pathlib import Path
from http.client import HTTPException
from ..v5 import instrument as base
from ..v6 import optics
from ..v7.sandbox import full_tick
from ..v5.policy import write_json

IDS = tuple(
    "try-hunt-" + s
    for s in (
        "particle-find",
        "particle-size",
        "pad-crack",
        "track-crack",
        "track-short",
        "patch-etched",
        "patch-unetched",
        "gap-particle",
        "cone-angle",
    )
)
LABELS = (
    "Loose particle",
    "Particle diameter",
    "Cracked pad",
    "Open track",
    "Short circuit",
    "Missing pillars",
    "Unetched film",
    "Electrode gap",
    "Pillar taper",
)
SAMPLES = (
    "varies",
    "varies",
    "soimems",
    "asic",
    "asic",
    "metalens",
    "metalens",
    "soimems",
    "metalens",
)
AUTO = frozenset(
    "autoBrightness autoCB autoContrast autoFocus autoLens autoSource autoStig autoStigCentre".split()
)
RESET = dict(wd=0.010, rot=0.0, srot=0.0, bsX=0.0, bsY=0.0)
ALLOWED = base._KEYS | set(RESET) | {"spot"}


def check_brief(c, index):
    if type(index) != int or index not in range(1, 10):
        raise PermissionError("Unknown task")
    i = index - 1
    if (
        c.get("id") != IDS[i]
        or c.get("title") != "Practice (0 points) · " + LABELS[i]
        or c.get("specimen") != SAMPLES[i]
        or c.get("answer") != ("measure" if index in (2, 7, 9) else "locate")
        or c.get("budget", {}).get("attempts") != 3
        or c.get("clock", {}).get("mode") != "simulated"
        or c.get("restart") is not True
        or c.get("attempts_left") != 3
        or c.get("timing") != "wall"
        or "Practice only." not in c.get("brief", "")
        or not AUTO.issubset(c.get("locked", []))
    ):
        raise PermissionError("Practice briefing mismatch")
    return c


def digest(s):
    return hashlib.sha256(s.encode()).hexdigest()


def verify_evidence(folder):
    import PIL.Image

    def read(name):
        return json.loads((folder / name).read_text())

    fs = read("frames.json")
    ts = read("tasks.json")
    if (
        not fs
        or len(ts) != 1
        or not ts[0].get("result")
        or not read("run.json").get("complete")
    ):
        raise PermissionError("Save the complete inspection first")
    if set(f["id"] for f in fs) != {s["frame"] for s in ts[0]["steps"]}:
        raise PermissionError("Untraced frame")
    for i, f in enumerate(fs, 1):
        if f["id"] != f"F{i:03d}":
            raise ValueError("Frame order mismatch")
        with PIL.Image.open(folder / (f["id"] + ".png")) as im:
            if list(im.size[::-1]) != f["shape"] or im.mode != "L":
                raise ValueError("Detector shape mismatch")
            im.verify()


class Instrument:
    _on_target = staticmethod(base.Sandbox._on_target)

    def __init__(
        self,
        key,
        index,
        folder,
        *,
        allow_end=False,
        operator="SEM_JEPA_Yichen",
        team="Nano_jacket",
        persistent=True,
    ):
        if type(index) != int or index not in range(1, 10):
            raise PermissionError("Practice only")
        if not isinstance(key, str) or not re.fullmatch(r"[A-Za-z0-9_-]{20,128}", key):
            raise ValueError("Invalid key")
        self._key = key
        self._sid = None
        self._owner = None
        self._end = False
        self._permit_end = allow_end
        self.index = index
        self.ident = IDS[index - 1]
        self.folder = Path(folder)
        self.user = (team, operator)
        self.http = (
            base._CurlConnection() if shutil.which("curl") else base._Connection()
        )
        self.fast = (
            base._Persistent()
            if persistent and Path(base.__file__).with_name("_persistent.so").is_file()
            else self.http
        )
        self.events = []
        self._prev = None
        self.stats = dict(
            requests=0,
            frames=0,
            retries=0,
            refreshes=0,
            http_s=0.0,
            requested_wait_s=0.0,
        )
        self.settings = optics.settings_for()
        self._stig = dict(stigX=0.0, stigY=0.0)
        self.usage = {}
        self._verified = False
        self._checked = False
        self._last = 0.0

    def shutdown(self):
        self.fast.close()
        if self.http is not self.fast:
            self.http.close()
        self._key = None

    def _route(self, op, body):
        if self.ident != IDS[self.index - 1] or self.index not in range(1, 10):
            raise PermissionError("Unsupported identity")
        if op == "identity" and body is None:
            return "GET", "/v1/me"
        if not self._verified:
            raise PermissionError("Operator not checked")
        path = "/v1/challenges/" + self.ident
        if op == "brief" and body is None:
            return "GET", path
        if op == "start" and self._checked and self._sid is None and body is None:
            self._checked = False
            return "POST", path + "/start"
        if (
            not self._sid
            or not re.fullmatch(r"[A-Za-z0-9_-]{22}", self._sid)
            or self._owner != digest(self.ident + self._sid)
        ):
            raise PermissionError("Unverified session")
        root = "/v1/sessions/" + self._sid + "/"
        if (
            op == "source"
            and self.usage
            and set(body) == {"values"}
            and set(body["values"]) == {"gtX", "gtY", "gsX", "gsY"}
        ):
            if any(
                type(v) not in (int, float) or not -1 <= v <= 1
                for v in body["values"].values()
            ):
                raise ValueError("Invalid source adjustment")
            return "POST", root + "controls"
        if op in ("image", "state") and body is None:
            return "GET", root + op
        if (
            op == "set"
            and isinstance(body, dict)
            and set(body) == {"values"}
            and set(body["values"]) == ALLOWED
            and self.usage
        ):
            v = body["values"]
            if any(v[k] != y for k, y in RESET.items()) or any(
                type(v[k]) not in (float, int) or not math.isfinite(v[k])
                for k in ALLOWED - {"detector", "res"}
            ):
                raise ValueError("Invalid controls")
            if (
                v["detector"] != "etd"
                or v["res"] not in ("512x384", "1024x768")
                or abs(v["stageX"]) > 0.00060001
                or abs(v["stageY"]) > 0.00060001
                or not 0 <= v["tilt"] <= math.pi / 4
            ):
                raise ValueError("Invalid scan")
            return "POST", root + "controls"
        if (
            op == "wait"
            and isinstance(body, dict)
            and set(body) == {"seconds"}
            and 0.001 <= body["seconds"] <= 60
            and self.usage
        ):
            return "POST", root + "wait"
        if op == "give-up" and self._end and self._permit_end and body is None:
            self._end = False
            return "POST", root + "give-up"
        raise PermissionError("Unsupported operation")

    def _call(self, op, body=None):
        method, path = self._route(op, body)
        payload = None if body is None else json.dumps(body, allow_nan=False).encode()
        conn = self.fast if path.startswith("/v1/sessions/") else self.http
        for n in range(4):
            time.sleep(max(0, 0.065 - (time.monotonic() - self._last)))
            self._last = t = time.monotonic()
            self.stats["requests"] += 1
            code = 0
            retry = None
            try:
                conn.request(
                    method,
                    path,
                    payload,
                    {"X-API-Key": self._key, "Content-Type": "application/json"},
                )
                resp = conn.getresponse()
                code = resp.status
                raw = resp.read(4500001)
                retry = resp.headers.get("Retry-After")
                resp.close()
            except (OSError, HTTPException):
                conn.close()
                if method == "GET" and n < 2:
                    self.stats["retries"] += 1
                    continue
                raise RuntimeError(
                    f"{op} transport failure. Check run state before continuing."
                ) from None
            finally:
                elapsed = time.monotonic() - t
                self.stats["http_s"] += elapsed
                self.events.append(
                    dict(op=op, status=code, wall_s=elapsed, **(body or {}))
                )
            if code == (201 if op == "start" else 200):
                if len(raw) > 4500000:
                    raise ValueError("Excessive reply")
                if op == "image":
                    return raw
                result = json.loads(raw)
                if (
                    not isinstance(result, dict)
                    or result.get("ok") is False
                    or result.get("errors")
                ):
                    raise ValueError("Request rejected")
                return result
            try:
                why = json.loads(raw).get("code")
            except Exception:
                why = None
            if why not in [
                "busy",
                "capacity",
                "rate_limited",
                "session_limit",
                "budget_spent",
                "run_over",
                "invalid",
                "instrument_refused",
                "unknown_control",
                "session_lost",
                "challenge_done",
            ]:
                why = "refused"
            if (
                code in (429, 503)
                and why in ("busy", "capacity", "rate_limited")
                and n < 3
                and (retry or "5").isdigit()
                and int(retry or 5) <= 60
            ):
                self.stats["retries"] += 1
                time.sleep(max(1, int(retry or 5)))
                continue
            raise RuntimeError(f"{op} HTTP {code} ({why})")

    def identify(self):
        me = self._call("identity")
        if (
            (me.get("team"), me.get("operator")) != self.user
            or me.get("kind") != "agent"
            or me.get("competition", {}).get("slug") != "sem-defect-hunt"
        ):
            raise PermissionError("Wrong operator or track")
        self._verified = True

    def briefing(self):
        return check_brief(self._call("brief"), self.index)

    def open(self):
        self.identify()
        c = self.briefing()
        safe = {
            k: c[k]
            for k in (
                "id",
                "title",
                "brief",
                "specimen",
                "budget",
                "locked",
                "answer",
                "answer_format",
                "start",
                "clock",
                "timing",
                "restart",
                "status",
                "tries",
                "attempts_left",
            )
        }
        self.folder.mkdir(parents=True, exist_ok=True)
        ticket = self.folder / f".T{self.index:02}.owner"
        if (
            c["status"] == "available"
            and c["tries"] == 0
            and c.get("session") is None
            and not ticket.exists()
        ):
            write_json(self.folder / f".T{self.index:02}.brief.json", safe)
            self._checked = True
            data = self._call("start")
            row = data["challenge"]
            sid = data["id"]
            if (
                row.get("id") != self.ident
                or row.get("status") != "open"
                or row.get("attempts_left") != 3
                or row.get("session", sid) != sid
                or row.get("title") != c["title"]
            ):
                raise PermissionError("Start response mismatch")
            if not re.fullmatch("[A-Za-z0-9_-]{22}", sid):
                raise PermissionError("Invalid response")
            ticket.write_text(digest(self.ident + sid))
        elif (
            c["status"] == "open"
            and c["tries"] == 1
            and ticket.exists()
            and c.get("session")
            and ticket.read_text() == digest(self.ident + c["session"])
        ):
            sid = c["session"]
        else:
            raise PermissionError("No restarts or takeover of existing runs")
        self._sid = sid
        self._owner = ticket.read_text()
        self.brief = safe
        initial = self.state()
        ro = initial["readouts"]
        if (
            not ro.get("beam")
            or not ro.get("sampleLoaded", True)
            or ro.get("touchAlarm")
            or ro.get("scan", {}).get("frozen")
            or not 0.006 <= ro["stage"]["wd"] <= 0.03
        ):
            raise RuntimeError("Unexpected initial instrument state")
        self.initial = {
            k: initial["controls"].get(k)
            for k in ALLOWED | {"gtX", "gtY", "gsX", "gsY"}
        }
        # A resumed practice session can retain its previously applied two-axis correction.
        self.resume_stig = None
        if (
            self.index == 9
            and c["status"] == "open"
            and abs(self.initial["focus"] - 0.00991768) < 1e-7
            and self.initial["mag"] > 20000
        ):
            self.resume_stig = {k: self.initial[k] for k in ("stigX", "stigY")}
        self._meter = ro["gunTransmission"]
        self._wd = 0.010
        self._focus = 0.009912
        self._x = self._y = 0.0
        self._width = 1270.0
        return safe

    def align_source(self):
        """Fit log transmission independently on each source axis using the public current meter."""
        from .adjust import source_peak

        axes = ("gtX", "gtY", "gsX", "gsY")
        origin = {k: self.initial[k] for k in axes}
        before = self._meter
        best = origin.copy()

        def measure(v):
            self._call("source", dict(values=v.copy()))
            r = self.state()
            optics._verify(r["controls"], v)
            return float(r["readouts"]["gunTransmission"])

        if before < 0.995:
            for k in axes:
                axis = origin[k]
                step = min(0.13, 1 - abs(axis))
                if step <= 0.01:
                    continue
                minus = measure(dict(origin, **{k: axis - step}))
                plus = measure(dict(origin, **{k: axis + step}))
                best[k] = max(
                    -1.0, min(1.0, axis + source_peak(minus, before, plus, step))
                )
            after = measure(best)
            if after < before:
                best = origin
                after = measure(origin)
        else:
            after = before
        self._meter = after
        print("Source transmission", round(before, 6), round(after, 6), flush=True)
        return dict(before=before, after=after, settings=best)

    def _track(self, r):
        run = r.get("run", {})
        if (
            run.get("attempts_used") != 0
            or run.get("timing") != "wall"
            or not 0 <= run.get("actions_used", -1) <= 420
            or run.get("time_used", -1) < 0
        ):
            raise PermissionError("Unconfirmed practice run or answer detected")
        self.usage = {
            k: run[k]
            for k in [
                "time_used",
                "wall_used",
                "sim_used",
                "timing",
                "actions_used",
                "attempts_used",
            ]
            if k in run
        }
        self.events[-1]["budget"] = self.usage
        self.events[-1]["transmission"] = r["readouts"].get("gunTransmission")
        return r

    def state(self):
        return self._track(self._call("state"))

    def _send(self, action, values=None):
        if (
            self.usage.get("actions_used", 420) > 410
            or self.usage.get("time_used", 1200) > 1180
        ):
            raise RuntimeError("Budget margin reached")
        if action == "image" and values is None:
            raw = self._call("image")
            if self.index == 9:
                # Preserve received detector planes even when the row test rejects a readout.
                from PIL import Image
                import io

                out = self.folder / "T09" / "packets"
                out.mkdir(exist_ok=True)
                name = "P%03d.png" % sum(
                    e["op"] == "image" and e["status"] == 200 for e in self.events
                )
                with Image.open(io.BytesIO(raw), formats=("PNG",)) as im:
                    if im.size != (1024, 768):
                        raise ValueError("Unexpected readout")
                    im.load()
                    im.info.clear()
                    im.save(out / name)
                self.events[-1]["plane"] = name
            return raw
        if action != "set" or not isinstance(values, dict):
            raise PermissionError("Only acquisition commands")
        values.update(
            optics.profile(self.settings, values["res"] == "1024x768"), **RESET
        )
        self._expected = dict(values)
        reply = self._call("set", dict(values=values))
        optics._verify(
            reply.get("applied", {}),
            {k: y for k, y in values.items() if k in reply.get("applied", {})},
        )
        return reply

    def _wait(self, seconds):
        if self._first_wait:
            seconds = max(seconds, 2.2) if self._prev is None else seconds
        else:
            seconds = full_tick(seconds)
        self._first_wait = False
        r = self._track(self._call("wait", dict(seconds=seconds)))
        self.stats["requested_wait_s"] += seconds
        ro = r["readouts"]
        base.Sandbox._guard(ro)
        optics._verify(r["controls"], self._expected)
        self.events[-1].update(clock_s=ro["t"], sweep_s=ro["frameTime"])
        return ro

    def acquire(self, x_um=None, y_um=None, hfw_um=None, quality=False, tilt_deg=0):
        if (
            not 0.00305 <= self._focus <= 0.04
            or set(self._stig) != {"stigX", "stigY"}
            or any(not -1 <= v <= 1 for v in self._stig.values())
        ):
            raise ValueError("Invalid optics")
        self._first_wait = True
        try:
            f = base.Sandbox.acquire(self, x_um, y_um, hfw_um, quality, tilt_deg)
        except base.FrameRejected:
            if self.index == 9:
                self.events[-1]["discarded"] = True
            raise
        if self.index == 9:
            self.events[-1]["usable_frame"] = "F%03d" % self.stats["frames"]
        used = optics.profile(self.settings, quality)
        f.update(used)
        f["readouts"].update(used, **self._stig, gunTransmission=self._meter)
        return f

    def end_saved(self, evidence):
        if not self._permit_end:
            raise PermissionError("Ending disabled")
        evidence = Path(evidence)
        if evidence.resolve().parent != self.folder.resolve():
            raise PermissionError("Unrelated evidence")
        verify_evidence(evidence)
        run = json.loads((evidence / "run.json").read_text())
        if (
            run["challenge"] != self.ident
            or run["usage"]["attempts_used"] != 0
            or run["owner"] != self._owner
        ):
            raise PermissionError("Wrong record")
        self.state()
        self._end = True
        result = self._call("give-up")
        if result.get("status") != "abandoned":
            raise RuntimeError("Unconfirmed closure")
        self._sid = None
        return "abandoned"
