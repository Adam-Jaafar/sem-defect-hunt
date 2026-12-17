"""Capture documentation screenshots of the Virtual SEM web UI, the way an operator would.

Opens the standalone (no-login, no API key) simulator page in the installed headless Chrome,
walks every control page, scrolls each panel with overlap, opens the auxiliary panels (hotkeys,
guide, SOP, tutorial, defect hunt, help pop-up, beam-spot viewer, chamber views, layouts, theme)
and saves one screenshot per view.

Drop-down lists are switched to list display (``<select size=n>``) before capture so that every
option name is legible; headless Chrome cannot render an opened native drop-down. Nothing here
connects to a competition server or uses an API key.

    python scripts/simulator_ui_screenshots.py --out report/simulator/screenshots
"""
from __future__ import annotations

import argparse
import io
import json
import sys
import time
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
from cdp_browser import Browser  # noqa: E402

URL = "https://virtual-sem-hackathon.bracara-photonics.com/"
OVERLAP_PX = 140


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="report/simulator/screenshots")
    ap.add_argument("--width", type=int, default=1600)
    ap.add_argument("--height", type=int, default=1200)
    ap.add_argument("--scale", type=float, default=1.5)
    ap.add_argument("--quality", type=int, default=90)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    index: list[dict] = []

    with Browser(args.width, args.height, scale=args.scale) as b:
        def shot(name: str, caption: str, settle: float = 1.5) -> None:
            time.sleep(settle)
            tmp = out / f"{name}.png"
            b.screenshot(tmp)
            Image.open(tmp).convert("RGB").save(out / f"{name}.jpg", quality=args.quality, optimize=True)
            tmp.unlink()
            index.append({"file": f"{name}.jpg", "caption": caption})
            print("saved", name)

        def click(selector: str) -> None:
            ok = b.js(f"(() => {{ const e = document.querySelector({json.dumps(selector)}); if (!e) return false; e.click(); return true; }})()")
            if not ok:
                raise RuntimeError(f"not found: {selector}")

        def page(name: str) -> None:
            click(f"#pageTabs [data-page={name}]")
            time.sleep(0.4)
            b.js("document.getElementById('sideBody').scrollTop = 0")

        def expand_selects() -> None:
            b.js("document.querySelectorAll('#sideBody select').forEach(s => { s.size = s.options.length; s.style.height = 'auto'; })")

        def side_positions() -> list[int]:
            sh, ch = b.js("(() => { const s = document.getElementById('sideBody'); return [s.scrollHeight, s.clientHeight]; })()")
            if sh <= ch:
                return [0]
            pos, y = [], 0
            while y < sh - ch:
                pos.append(y)
                y += ch - OVERLAP_PX
            pos.append(sh - ch)
            return pos

        def scroll_side(y: int) -> None:
            b.js(f"document.getElementById('sideBody').scrollTop = {y}")

        def wide_side(px: int | None) -> None:
            cols = f"minmax(0,1fr) 6px minmax(0,1fr) {px}px" if px else ""
            b.js(f"document.getElementById('app').style.gridTemplateColumns = '{cols}'; window.dispatchEvent(new Event('resize'))")
            time.sleep(0.6)

        def close_dialog(dialog_id: str) -> None:
            b.js(f"[...document.querySelectorAll('#{dialog_id} button')].find(e => e.innerText.trim() === 'Close')?.click()")
            time.sleep(0.4)

        b.goto(URL, wait_s=9)
        shot("01_welcome", "Start-up: welcome screen with live SEM preview and the competition-connect buttons.")
        click("#splashClose")
        click("#btnAF")
        time.sleep(5)
        click("#btnABC")
        time.sleep(4)

        page("beam")
        expand_selects()
        pos = side_positions()
        for k, y in enumerate(pos, 1):
            scroll_side(y)
            shot(f"02_beam_control_{k}", f"Beam Control page, panel scrolled {k}/{len(pos)} "
                 "(sections: Vacuum, Column, Magnification, Beam, Scan rotation, Beam deceleration, "
                 "Detectors, Scan & capture).")

        page("nav")
        expand_selects()
        wide_side(600)
        shot("03_navigation", "Navigation page (panel widened so the full specimen descriptions fit): 5-axis "
             "stage (X, Y, Z/WD, rotation, tilt), Home stage, specimen library (12 specimens) and random seed.")
        wide_side(None)

        page("det")
        expand_selects()
        shot("04_detectors", "Detectors page: ETD, In-lens, BSD and LVD detectors, display colour map, notes.")

        page("align")
        expand_selects()
        for k, (val, label) in enumerate([("lens", "Final Lens Alignment (lens modulator / wobble)"),
                                          ("stigc", "Stigmator Alignment (stigmator-centre modulators)"),
                                          ("source", "Source Tilt and Shift (crossover / source modulator)")], 1):
            b.js(f"(() => {{ const s = document.getElementById('alignSel'); s.value = '{val}'; s.dispatchEvent(new Event('change', {{bubbles: true}})); }})()")
            expand_selects()
            shot(f"05_alignments_{k}", f"Alignments page: {label}.")

        page("beam")
        click("#keysToggle")
        shot("06_hotkeys", "SEM monitor toolbar (Home, Reduced, Draw area, Freeze, Defect hunt, layout buttons) "
             "and the Hotkeys overlay.")
        click("#keysToggle")

        b.js("document.getElementById('btnSpotView').scrollIntoView({block: 'center'})")
        click("#btnSpotView")
        click("#tbReduced")
        shot("07_reduced_area_spot_viewer", "Reduced-area scan active on the SEM monitor and the beam-spot "
             "(probe-shape) viewer opened in the Beam section.", settle=3.0)
        click("#tbReduced")
        click("#btnSpotView")

        click("[data-help=beam]")
        shot("08_help_popup", "Context help: every section has a '?' pop-up that links into the built-in guide.")
        b.js("document.getElementById('helpPopClose')?.click()")

        click("#btnHunt")
        shot("09_defect_hunt", "Built-in Defect hunt training mode (local, standalone page).", settle=3.0)
        b.js("document.getElementById('huntPopOk')?.click()")
        time.sleep(0.5)
        shot("10_defect_hunt_panel", "Defect hunt in progress: identify / hint / reveal controls.", settle=1.0)
        if b.js("document.getElementById('btnHunt').classList.contains('on')"):
            click("#btnHunt")

        click("#btnGuide")
        shot("11_guide", "Built-in guide: 30 topics from SEM physics to alignment, charging and the model's limitations.")
        click("#guideClose")
        click("#btnSop")
        shot("12_sop", "Standard operating procedure (SOP) with screenshots.")
        click("#guideClose")
        click("#btnAbout")
        shot("13_about", "About page.")
        click("#guideClose")

        click("#btnTour")
        shot("14_tutorial", "Tutorial menu: 'Operate the SEM' and 'Play on a competition server' walkthroughs.")
        b.js("[...document.querySelectorAll('#tourMenu button')].find(e => e.innerText.includes('Operate the SEM'))?.click()")
        shot("14b_tutorial_step", "Interactive walkthrough: each step highlights the control to use.", settle=2.0)
        b.js("document.getElementById('tourExit')?.click()")
        close_dialog("tourMenu")
        time.sleep(0.5)

        click("#camSample")
        shot("15_chamber_sample_view", "3D chamber, Sample camera: stub, specimen and pole piece drawn to scale.", settle=2.5)

        page("beam")
        click("#btnVent")
        shot("16_vented_coating", "Chamber vented: the sputter-coating selector (Au, Pt, C) becomes active.", settle=6.0)

        click("#tbFloat")
        shot("17_floating_windows", "Free-floating window layout.", settle=2.0)
        click("#tbFloat")
        click("#btnTheme")
        shot("18_dark_theme", "Dark theme (the ◐ button toggles light / dark).", settle=2.0)

        # Function inventory: every button / field label with its tooltip, for the report's table.
        inventory = b.js("""(() => {
          const out = [];
          document.querySelectorAll('button[id]').forEach(e => out.push({id: e.id, kind: 'button',
              text: e.innerText.trim().replace(/\\s+/g, ' '), title: e.title || e.getAttribute('aria-label') || ''}));
          document.querySelectorAll('input[id], select[id]').forEach(e => {
              const lab = document.querySelector(`label[for="${e.id}"]`);
              out.push({id: e.id, kind: e.tagName.toLowerCase() + (e.type ? ':' + e.type : ''),
                        text: lab ? lab.innerText.trim().replace(/\\s+/g, ' ') : '', title: e.getAttribute('aria-label') || e.title || ''});
          });
          return out;
        })()""")
        (out / "ui_inventory.json").write_text(json.dumps(inventory, indent=1, ensure_ascii=False), encoding="utf-8")

    (out / "index.json").write_text(json.dumps(index, indent=1, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
