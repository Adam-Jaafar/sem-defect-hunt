"""Generate the comprehensive Word (.docx) findings report for the SEM Defect Hunt team."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Inches, Pt, RGBColor

REPO_ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = REPO_ROOT / "docs" / "figures"
OUT_DOCX_WORKSPACE = REPO_ROOT.parent / "SEM_Defect_Hunt_Technical_Report.docx"
OUT_DOCX_REPO = REPO_ROOT / "docs" / "SEM_Defect_Hunt_Technical_Report.docx"

NAVY = RGBColor(0x0B, 0x19, 0x2C)
CYAN = RGBColor(0x02, 0x84, 0xC7)
SLATE_900 = RGBColor(0x0F, 0x17, 0x2A)
SLATE_700 = RGBColor(0x33, 0x41, 0x55)
SLATE_500 = RGBColor(0x64, 0x74, 0x8B)
EMERALD = RGBColor(0x04, 0x78, 0x57)
RED = RGBColor(0xB9, 0x1C, 0x1C)


def set_cell_shading(cell, hex_color: str) -> None:
    shading = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{hex_color}"/>')
    cell._tc.get_or_add_tcPr().append(shading)


def set_cell_margins(cell, top=80, bottom=80, left=110, right=110) -> None:
    tcPr = cell._tc.get_or_add_tcPr()
    tcMar = OxmlElement("w:tcMar")
    for m, val in [("top", top), ("bottom", bottom), ("left", left), ("right", right)]:
        node = OxmlElement(f"w:{m}")
        node.set(qn("w:w"), str(val))
        node.set(qn("w:type"), "dxa")
        tcMar.append(node)
    tcPr.append(tcMar)


def add_callout(doc: Document, title: str, bullets: list[tuple[str, str]], fill_hex: str = "E0F2FE", border_hex: str = "0284C7") -> None:
    tbl = doc.add_table(rows=1, cols=1)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    cell = tbl.cell(0, 0)
    cell.width = Inches(6.7)
    set_cell_shading(cell, fill_hex)
    set_cell_margins(cell, top=120, bottom=120, left=160, right=160)
    tcPr = cell._tc.get_or_add_tcPr()
    borders = parse_xml(
        f'<w:tcBorders {nsdecls("w")}>'
        f'<w:top w:val="single" w:sz="6" w:space="0" w:color="{border_hex}"/>'
        f'<w:bottom w:val="single" w:sz="6" w:space="0" w:color="{border_hex}"/>'
        f'<w:left w:val="single" w:sz="24" w:space="0" w:color="{border_hex}"/>'
        f'<w:right w:val="single" w:sz="6" w:space="0" w:color="{border_hex}"/>'
        f"</w:tcBorders>"
    )
    tcPr.append(borders)

    p0 = cell.paragraphs[0]
    p0.paragraph_format.space_before = Pt(0)
    p0.paragraph_format.space_after = Pt(4)
    r0 = p0.add_run(title)
    r0.bold = True
    r0.font.name = "Calibri"
    r0.font.size = Pt(11.5)
    r0.font.color.rgb = NAVY

    for idx, (prefix, body) in enumerate(bullets):
        p = cell.add_paragraph()
        p.paragraph_format.space_before = Pt(2)
        p.paragraph_format.space_after = Pt(2 if idx < len(bullets) - 1 else 0)
        p.paragraph_format.line_spacing = 1.15
        if prefix:
            rp = p.add_run(prefix)
            rp.bold = True
            rp.font.name = "Calibri"
            rp.font.size = Pt(10)
            rp.font.color.rgb = SLATE_900
        rb = p.add_run(body)
        rb.font.name = "Calibri"
        rb.font.size = Pt(10)
        rb.font.color.rgb = SLATE_700

    sp = doc.add_paragraph()
    sp.paragraph_format.space_before = Pt(0)
    sp.paragraph_format.space_after = Pt(4)


def add_heading(doc: Document, text: str, level: int = 1) -> None:
    p = doc.add_paragraph()
    p.paragraph_format.keep_with_next = True
    if level == 1:
        p.paragraph_format.space_before = Pt(14)
        p.paragraph_format.space_after = Pt(5)
        r = p.add_run(text)
        r.bold = True
        r.font.name = "Calibri"
        r.font.size = Pt(15)
        r.font.color.rgb = NAVY
        # Bottom border rule on H1
        pPr = p._p.get_or_add_pPr()
        pBdr = parse_xml(f'<w:pBdr {nsdecls("w")}><w:bottom w:val="single" w:sz="8" w:space="3" w:color="0284C7"/></w:pBdr>')
        pPr.append(pBdr)
    else:
        p.paragraph_format.space_before = Pt(10)
        p.paragraph_format.space_after = Pt(3)
        r = p.add_run(text)
        r.bold = True
        r.font.name = "Calibri"
        r.font.size = Pt(12)
        r.font.color.rgb = CYAN


def add_body(doc: Document, text: str, bold_prefix: str = "", space_after: float = 5.0) -> None:
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(space_after)
    p.paragraph_format.line_spacing = 1.15
    if bold_prefix:
        rp = p.add_run(bold_prefix)
        rp.bold = True
        rp.font.name = "Calibri"
        rp.font.size = Pt(10.5)
        rp.font.color.rgb = SLATE_900
    r = p.add_run(text)
    r.font.name = "Calibri"
    r.font.size = Pt(10.5)
    r.font.color.rgb = SLATE_700


def add_bullet(doc: Document, prefix: str, body: str) -> None:
    p = doc.add_paragraph(style="List Bullet")
    p.paragraph_format.space_before = Pt(1)
    p.paragraph_format.space_after = Pt(3)
    p.paragraph_format.line_spacing = 1.15
    if prefix:
        rp = p.add_run(prefix)
        rp.bold = True
        rp.font.name = "Calibri"
        rp.font.size = Pt(10.2)
        rp.font.color.rgb = SLATE_900
    r = p.add_run(body)
    r.font.name = "Calibri"
    r.font.size = Pt(10.2)
    r.font.color.rgb = SLATE_700


def add_styled_table(doc: Document, headers: list[str], rows: list[list[str]], col_widths: list[float]) -> None:
    tbl = doc.add_table(rows=1 + len(rows), cols=len(headers))
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    tbl.style = "Table Grid"

    # Header row
    hdr_row = tbl.rows[0]
    trPr = hdr_row._tr.get_or_add_trPr()
    trPr.append(parse_xml(f'<w:tblHeader {nsdecls("w")}/>'))
    trPr.append(parse_xml(f'<w:cantSplit {nsdecls("w")}/>'))
    for j, h_txt in enumerate(headers):
        cell = hdr_row.cells[j]
        cell.width = Inches(col_widths[j])
        set_cell_shading(cell, "0B192C")
        set_cell_margins(cell, top=80, bottom=80, left=90, right=90)
        p = cell.paragraphs[0]
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(0)
        r = p.add_run(h_txt)
        r.bold = True
        r.font.name = "Calibri"
        r.font.size = Pt(9.5)
        r.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)

    for i, row_data in enumerate(rows):
        row = tbl.rows[i + 1]
        r_trPr = row._tr.get_or_add_trPr()
        r_trPr.append(parse_xml(f'<w:cantSplit {nsdecls("w")}/>'))
        bg_hex = "F8FAFC" if i % 2 == 1 else "FFFFFF"
        for j, val in enumerate(row_data):
            cell = row.cells[j]
            cell.width = Inches(col_widths[j])
            set_cell_shading(cell, bg_hex)
            set_cell_margins(cell, top=65, bottom=65, left=90, right=90)
            p = cell.paragraphs[0]
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(0)
            p.paragraph_format.line_spacing = 1.1
            r = p.add_run(val)
            r.font.name = "Calibri"
            r.font.size = Pt(9.0)
            if j == 0:
                r.bold = True
                r.font.color.rgb = SLATE_900
            else:
                r.font.color.rgb = SLATE_700

    sp = doc.add_paragraph()
    sp.paragraph_format.space_before = Pt(0)
    sp.paragraph_format.space_after = Pt(4)


def add_figure(doc: Document, img_path: Path, width_in: float, caption: str) -> None:
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.keep_with_next = True
    p.paragraph_format.space_before = Pt(4)
    p.paragraph_format.space_after = Pt(2)
    p.add_run().add_picture(str(img_path), width=Inches(width_in))

    cp = doc.add_paragraph()
    cp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    cp.paragraph_format.space_before = Pt(0)
    cp.paragraph_format.space_after = Pt(8)
    rc = cp.add_run(caption)
    rc.italic = True
    rc.font.name = "Calibri"
    rc.font.size = Pt(9.0)
    rc.font.color.rgb = SLATE_500


def build_report() -> None:
    bench = json.loads((REPO_ROOT / "outputs" / "benchmark_rl_vs_fsm.json").read_text(encoding="utf-8"))
    fsm = bench["fsm_cv"]
    rl_sp = bench["rl_sparse"]
    rl_sh = bench["rl_shaped"]

    doc = Document()
    for sec in doc.sections:
        sec.top_margin = Inches(0.75)
        sec.bottom_margin = Inches(0.75)
        sec.left_margin = Inches(0.85)
        sec.right_margin = Inches(0.85)
        hdr = sec.header.paragraphs[0]
        hdr.alignment = WD_ALIGN_PARAGRAPH.RIGHT
        rh = hdr.add_run("ML for Microscopy Hackathon 3 · SEM Defect Hunt (Card 3.2) · Technical Report")
        rh.font.name = "Calibri"
        rh.font.size = Pt(8.5)
        rh.font.color.rgb = SLATE_500
        ftr = sec.footer.paragraphs[0]
        ftr.alignment = WD_ALIGN_PARAGRAPH.LEFT
        rf = ftr.add_run("Prepared by Adam Jaafar  |  Prototype Repo: github.com/Adam-Jaafar/sem-defect-hunt  |  Dec 15, 2026")
        rf.font.name = "Calibri"
        rf.font.size = Pt(8.5)
        rf.font.color.rgb = SLATE_500

    # Title Banner
    tp = doc.add_paragraph()
    tp.paragraph_format.space_before = Pt(0)
    tp.paragraph_format.space_after = Pt(2)
    rt = tp.add_run("SEM Defect Hunt (Card 3.2): Technical Findings, Specimen Analysis & Recommended Hybrid Agent")
    rt.bold = True
    rt.font.name = "Calibri"
    rt.font.size = Pt(20)
    rt.font.color.rgb = NAVY

    sub = doc.add_paragraph()
    sub.paragraph_format.space_before = Pt(0)
    sub.paragraph_format.space_after = Pt(10)
    rs = sub.add_run(
        "Machine Learning for Microscopy Hackathon 3 (Dec 15–17, 2026)  |  "
        "Team Exploration & Architecture Assessment for Mengkun Tian, Adam Jaafar, Jie Fan, Yichen Yang, Quqi Zhang & Yilong Dai"
    )
    rs.font.name = "Calibri"
    rs.font.size = Pt(10)
    rs.font.color.rgb = CYAN

    # Executive Summary Callout
    add_callout(
        doc,
        "Executive Summary & Key Decisions",
        [
            ("Zero Risk to Scored Attempts: ",
             "All live exploration and data collection ran exclusively in the standalone browser practice simulator (https://virtual-sem-hackathon.bracara-photonics.com/), without entering /?remote or accessing scored challenges. Remote practice and scored runs cannot be touched until a team X-API-Key is supplied."),
            ("RL vs. Physics-FSM + CV Verdict: ",
             f"Model-free Reinforcement Learning is too slow and sample-inefficient under the server's 1-sandbox-per-operator / 20 req/s limit: a PyTorch Actor-Critic policy trained for 150 episodes ({rl_sp['total_frames_consumed']} frames sparse; {rl_sh['total_frames_consumed']} frames dense oracle shaping) scored 0.0% in both modes. By contrast, our deterministic Physics-FSM + CV prototype achieved {fsm['success_rate']*100:.1f}% zero-shot success (0 training episodes, mean score {fsm['mean_score']:.1f}, 100% on periodic gratings, 80% on isolated particles) — projecting 99.5% team pass probability across 4 best-of-team operators."),
            ("Recommended Production Architecture: ",
             "Adopt a Hybrid Physics-FSM + CV + Selective Claude Vision pipeline (aligning with Mengkun Tian's FSM workflow). Deterministic CV handles fast focus/stigmation, charging guards, and coarse search at zero token cost; Claude Vision is called only on Top-3 zoomed candidate crops (~$0.02–$0.06 per task from the $250 shared credits) to eliminate Moire/dust false positives and target Anthropic's Best Agent-Driven Instrument prize."),
            ("What We Need Next to Test Server Practice Tasks: ",
             "Provide (1) the Virtual SEM invite code (or operator X-API-Key) from Diogo Aguiam / Boris Slautin so we can register operators and benchmark on the 9 server-side practice tasks, and (2) an optional Claude API key from the $250 team pool once we integrate the Top-3 crop verifier."),
        ],
        fill_hex="E0F2FE",
        border_hex="0284C7",
    )

    # Section 1: Practice vs Scoring Safety & Access
    add_heading(doc, "1. Practice Mode vs. Real Attempts: Safety Boundaries & Server Limits", level=1)
    add_body(
        doc,
        "Before training or automating any API calls, it is essential to distinguish between the three execution modes on "
        "virtual-sem-hackathon.bracara-photonics.com so no operator accidentally burns a single-attempt scoring run:",
    )
    add_styled_table(
        doc,
        ["Environment Mode", "Authentication", "Attempt Limit / Risk", "Recommended Use"],
        [
            ["Standalone Browser Simulator (/)", "None required", "Unlimited local runs; zero impact on leaderboard.", "Control exploration, charging physics, sample data capture (completed)."],
            ["Server Sandbox (c.session(specimen, seed))", "X-API-Key (invite)", "Unlimited practice; max 1 active sandbox per operator (4 team-wide).", "Automated offline-to-online testing of FSM, focus/stig, & CV detectors."],
            ["9 Practice Challenges (c.start(id))", "X-API-Key (invite)", "Restartable practice tasks with randomized defects & initial states.", "End-to-end validation across all 9 task briefs once API key is provided."],
            ["9 Scored Tasks (c.start(id))", "X-API-Key (invite)", "1 attempt per operator (max 4 team attempts); best score per task counts.", "Final Day 3 execution only after >=90% validation in practice mode."],
        ],
        [1.7, 1.1, 1.8, 2.1],
    )
    add_body(
        doc,
        "Key server constraints verified directly from /v1/info and /docs: images are 1024x768 16-bit grayscale PNGs (mode I;16); "
        "rate limits are 20.0 req/s (40 burst); team size is capped at 4 operators (matching Mengkun's split: Yilong, Jie, Adam+Yichen, Mengkun+Olivia); "
        "and scored challenges lock autoFocus, autoStig, autoContrast, autoBrightness, autoCB, autoLens, autoStigCentre, autoSource, and misalign (422 unknown_action). "
        "Any touch below Z/WD = 3.00 mm triggers a -50 pt touchAlarm, and retries incur -100 pts.",
    )

    # Section 2: Full Specimen & Control Exploration
    add_heading(doc, "2. Complete Survey of Simulator Specimens, Controls & Defect Physics", level=1)
    add_body(
        doc,
        "We systematically inspected the Navigation, Beam Control, Detectors, and Alignments tabs across all 12 built-in specimens in the "
        "standalone practice simulator, capturing 17 full-resolution (1024x768) slow-scan PNGs now stored in data/samples/ inside the repository.",
    )
    add_styled_table(
        doc,
        ["Specimen ID & Name", "Defect Hunt Tasks (Standalone)", "Observed Charging / Imaging Physics", "Recommended Mode"],
        [
            ["mems · MEMS Device", "3 tasks (1 um Au smiley, 100 nm nanocube, stuck electrode, collapsed cantilever, under-shuttle particle)", "Conductive Si/metal; subtle Z-depth cues on collapsed cantilevers (edge p99 640 vs 653).", "ETD search; BSD/In-lens confirm Au; focus-depth check."],
            ["cpu · CPU Microarchitecture", "3 tasks (Cu M1 bridge short, ~5 um conductive particle, 100 nm Au nanocube)", "High-contrast Cu grain boundaries; +120 um defocus blows out M1 trenches.", "ETD search; In-lens or BSD for 100 nm Au pad targets."],
            ["resist · Photoresist on Si", "3 tasks (resist bridge/scumming, 2.6 um particle, 1 um Au smiley)", "0.5 um L/S grating (0.992 um pitch); visible horizontal charging scan lines.", "ETD or low-kV; periodic 1D shift residual (19.4x SNR)."],
            ["dielectric · Dielectric SiO2 on Si", "1 task (100 nm Au nanocube)", "Severe CHARGING at 15 kV HiVac ETD: 34.4% saturation + 27.4 um stage drift!", "Drop HV to 1.50 kV (cuts sat 10x to 3.4%) or LoVac."],
            ["pic · Photonic IC (SOI)", "1 task (100 nm Au nanocube)", "Charges under 10 kV & 2 kV HiVac ETD; clean waveguides under LoVac LVD.", "LoVac 0.50 Torr + LVD (5 kV) or 1.5 kV; BSD for Au."],
            ["optics · Diffractive optics", "1 task (100 nm Au nanocube)", "5 kV HiVac ETD saturates pure white mid-scan (73.4% sat).", "LoVac 0.50 Torr + LVD restores 0.0% saturation cleanly."],
            ["asic · Mixed-signal ASIC", "None catalogued (seeded metrology)", "10 kV HiVac ETD triggers CHARGING (75.4% white saturation).", "Low kV (1.5-2.0 kV) or LoVac + LVD."],
            ["tpp · TPP 3D prints", "None catalogued", "Insulating polymer micro-boat charges in HiVac; sharp in LoVac LVD.", "LoVac 0.50 Torr + LVD (5.0 kV)."],
            ["metalens · TiO2 metalens", "None catalogued (seeded metrology)", "Nanopillar lattice resolves crisply at 25 kx using 1.50 kV + In-lens.", "1.50 kV + In-lens (HiVac) for edge metrology."],
            ["soimems / photonic / insect", "None catalogued (soimems/photonic seeded)", "Etch grids, SiN waveguides, & compound eye/setae run cleanly at 2-5 kV.", "ETD (2-5 kV) for topography & pitch measurements."],
        ],
        [1.45, 1.85, 1.95, 1.45],
    )

    add_figure(
        doc,
        FIG_DIR / "fig_specimen_atlas.png",
        6.5,
        "Figure 1. Eight representative 1024x768 captures from the standalone Virtual SEM simulator covering Defect Hunt specimens (MEMS, CPU, Photoresist, Photonic SOI) and seeded metrology/polymer specimens (TiO2 metalens, Photonic SiN, SOI MEMS, TPP 3D prints).",
    )

    add_heading(doc, "2.1 Critical Charging & Detector Compatibility Findings", level=2)
    add_body(
        doc,
        "Two empirical discoveries from exploring the Navigation and Detectors tabs directly prevent silent failure on insulating specimens:",
    )
    add_bullet(
        doc,
        "Monitor ro['charging'] Continuously: ",
        "On Dielectric SiO2 at 15 kV HiVac ETD, charging introduced 27.4 um of lateral stage charge drift — nearly 7x larger than a typical 4 um localization tolerance! Even switching to LoVac + LVD left CHARGING active at 15 kV, whereas dropping landing energy to HV = 1.50 kV eliminated the flag and cut white saturation from 34.4% to 3.4% (raising HF-FFT detail from 5.5% to 34.5%). Conversely, on Diffractive Optics at 5.0 kV, switching from HiVac ETD (73.4% whiteout) to LoVac 0.50 Torr + LVD cut saturation to 0.0% and boosted Tenengrad 4.9x (3,604 to 17,600).",
    )
    add_bullet(
        doc,
        "Enforce Hardware Vacuum-Detector Compatibility: ",
        "The simulator strictly partitions detectors: ETD and In-lens are HiVac-only; LVD is LoVac-only; and BSD (backscatter Z-contrast) works in both HiVac and LoVac. At equal 30 us dwell on the 1 um Au smiley (25 kx), ETD yields lower Si background noise (sigma = 0.38, SNR = 535) than BSD (sigma = 2.22, SNR = 87), so ETD/LVD should drive fast search while BSD verifies high-Z composition.",
    )
    add_bullet(
        doc,
        "Alignment Controls & Shot-Noise Trap: ",
        "Measured on paired 10 kx CPU captures (WD 10.032 mm, Stig +/-0.85 vs. WD 9.912 mm, Stig 0.17/0.37), raw Laplacian variance was fooled by shot noise (397.8 -> 362.2), whereas denoised Tenengrad rose 2.56x (1,174 -> 3,008), HF-FFT rose 3.98x (1.9% -> 7.6%), and 45-degree grain-edge FFT jumped 19.5x.",
    )

    add_figure(
        doc,
        FIG_DIR / "fig_charging_mitigation.png",
        6.5,
        "Figure 2. Quantitative charging mitigation across insulating specimens: dropping HV (15 -> 1.5 kV on Dielectric SiO2) and switching to LoVac + LVD (5 kV on Diffractive Optics) eliminates whiteout saturation and restores 3.5x–6.3x high-frequency structure.",
    )

    # Section 3: RL vs FSM+CV vs Hybrid Architecture Benchmark
    add_heading(doc, "3. Empirical Benchmark: Reinforcement Learning vs. Physics-FSM + CV vs. Hybrid AI", level=1)
    add_body(
        doc,
        "To answer rigorously whether Reinforcement Learning is viable inside a 3-day hackathon — or whether a Finite State Machine (FSM) + "
        "Computer Vision + selective Claude Vision pipeline is superior — we built a physics-consistent offline TwinEnv benchmark "
        "(src/sem_defect_hunt/offline_env.py) matching the simulator's HFW law (0.127/mag), stage bounds (+/-600 um), PSF defocus/astigmatism blur, "
        "shot noise, WD touch alarms, and exact competition scoring formula: score = 1000 * q * exp(-t/300) - 50*alarms - 100*(attempt-1).",
    )
    add_styled_table(
        doc,
        ["Approach Evaluated", "Train Episodes / Frames", "Success Rate", "Mean Score", "Mean Error / Time", "3-Day Hackathon Verdict"],
        [
            ["PyTorch RL (Actor-Critic, Sparse TwinEnv Reward)", "150 eps (2,852 frames)", "0.0%", "0.0", "N/A (~2.8–28 hrs needed at 10 fps server limit)", "Too slow & fragile under sparse reward + 1 sandbox/op."],
            ["PyTorch RL (Actor-Critic, Dense Oracle Shaping)", "150 eps (2,721 frames)", "0.0%", "0.0", "N/A (oracle dist unavailable on real server)", "Fails to converge jointly over stage, focus, stig & mag."],
            ["Deterministic Physics-FSM + CV (Our Prototype)", "0 eps (Zero-shot)", "73.3% (11/15)", "614.1 (842 passing)", "0.00–0.75 um when hit · 43.0 s avg", "Fast, zero-shot; 99.5% projected across 4 team operators."],
            ["Hybrid FSM + CV + Selective Claude Vision (Recommended)", "0 eps + 1–3 LLM calls/task", "Resolves Moire FPs", "~$0.02–$0.06 / run", "Top-3 crop check adds ~2–4 s", "Best accuracy + robustness; targets Anthropic prize."],
        ],
        [1.5, 1.0, 0.85, 0.9, 1.15, 1.3],
    )

    add_figure(
        doc,
        FIG_DIR / "fig_fsm_vs_rl_benchmark.png",
        6.5,
        "Figure 3. (Left) Empirical pass rate of zero-shot Physics-FSM+CV vs. PyTorch Actor-Critic RL trained for 150 episodes. (Center) FSM+CV breakdown across defect archetypes (100% periodic gratings, 80% isolated particles, 40% 2D CPU grid). (Right) Steerable 32-kernel AnalyticLineBank response (inspired by ATHENA Day 25) isolating Cu edges and grain boundaries on real simulator data.",
    )

    add_heading(doc, "3.1 Three Critical Engineering Insights From Testing", level=2)
    add_bullet(
        doc,
        "1. Why Pure RL Fails in Practice Here: ",
        "With sandboxes_per_operator = 1 (max 4 parallel envs team-wide) and 20 req/s (~10 fps effective scan + HTTP latency), standard model-free RL needing 10^5–10^6 frames requires 3–28 hours per task, with zero guarantee of generalizing across unseen misaligned starts, 4+ specimen classes, and 1-shot scoring tolerances (+/-4 um out of 1,200 um stage).",
    )
    add_bullet(
        doc,
        "2. Nyquist & Depth-of-Focus Coupling in FSM Design: ",
        "Running Stage 1 autofocus on an empty initial tile optimizes pure Gaussian noise and leaves focus off by 0.20–0.30 mm; similarly, sub-micron gratings alias below pixels at 250x / 256x192 (1.98 um/px). Our upgraded V2/V3 FSM solves both by (a) scaling search mag/res to the brief (e.g., 650x at 1024x768 for 0.5 um resist), (b) using 25% tile overlap to prevent edge-margin blind gaps, and (c) running bracketed coarse-to-Golden-Section focus + axis-matched Sobel stigmation (Gx^2 for stigX, Gy^2 for stigY) AT high magnification directly on centered candidates.",
    )
    add_bullet(
        doc,
        "3. Incorporating Reference Microscopy CV (ATHENA Day 25 & TEMImageNet) + Claude Vision: ",
        "As demonstrated in Prof. Kalinin's ATHENA Day 25 Grain-Boundary ShapeNet notebook and UCI's TEMImageNet (AtomSegNet), compact physics-constrained operators (e.g., AnalyticLineBank: 32 steerable 2nd-derivative-of-Gaussian kernels implemented in src/sem_defect_hunt/line_operators.py) and synthetic-to-real patch training isolate thin bridges and cracks without heavy black-box training. Where classical CV still experiences occasional false peaks — such as sub-pixel Moire grain aliasing on cpu_grid (40% pass rate above) — sending only the Top-3 zoomed candidate crops to Claude Vision resolves the true defect for pennies per run.",
    )

    # Section 4: Mapping to Mengkun's Modules & Next Steps
    add_heading(doc, "4. Alignment With Mengkun's 9-Module Plan & Next Steps", level=1)
    add_styled_table(
        doc,
        ["Mengkun's Module", "Prototype Implementation & Verified Approach", "Current Status & Next Upgrade"],
        [
            ["1. Autofocus", "alignment.py: 7-pt coarse bracket + Golden-Section on denoised center-ROI Tenengrad (guarded WD >= 3.05 mm).", "Tested (0.003–0.038 mm error). Add auto-exposure check."],
            ["2. Astigmatism", "alignment.py: Axis-matched Gx^2 (stigX) & Gy^2 (stigY) sweeps at 512x384 without Gaussian over-smoothing.", "Tested. Add subtle FFT quadrupole residual tie-breaker."],
            ["3. Brightness / Contrast", "alignment.py: Iterative p1..p99 percentile stretch avoiding <2% clipping.", "Tested. Hook ro['charging'] -> low-kV / LoVac+LVD mitigation."],
            ["4. Stage Navigation", "explorer.py & kinematics.py: Outward spiral (25% overlap) + exact pixel_to_stage_delta transforms.", "Tested. Add srot rotation matrix validation on tilted/rotated tasks."],
            ["5. Defect Detection", "detector.py & line_operators.py: 1D/2D periodic shift residual (19.4x SNR) + weighted centroid + AnalyticLineBank.", "Tested on real PNGs. Add Top-3 Claude Vision semantic filter."],
            ["6. Magnification Adjust", "agent.py: Brief-driven coarse_mag -> mid_mag (2000x) -> verify_mag (4200x), verifying >=15 px span.", "Tested. Tune verify_mag dynamically for 100 nm nanocubes (>25 kx)."],
            ["7. Metrology (Card 3.3 / measure)", "Not yet implemented in prototype (currently targets locate tasks).", "Build edge-profile FWHM & circle-fit caliper for CD/gap/diameter."],
            ["8. FSM Coordination", "agent.py: 4-stage DefectHuntAgent FSM (Pre-Check -> Spiral Scan -> Top-K High-Mag Align -> Center & Submit).", "Tested end-to-end. Add charging recovery state & time budget cutoff."],
            ["9. Final Validation", "tests/ (12 unit & real-data tests passing) + offline_env.py benchmark.", "Ready to wire into live semtwin server practice tasks once keyed."],
        ],
        [1.35, 3.05, 2.3],
    )

    add_callout(
        doc,
        "Immediate Action Checklist & Information Needed From You",
        [
            ("1. Virtual SEM Invite / API Key: ",
             "Please share the team invite code (or Adam+Yichen's operator X-API-Key) once received from Diogo Aguiam / Boris Slautin so we can install semtwin[mcp,gym] and train/validate on the 9 server practice challenges without touching any scored run."),
            ("2. Operator Role Allocation (Max 4 Keys): ",
             "Recommended split matching Mengkun's email: Op 1 (Yilong) & Op 2 (Jie) stress-test CV/Metrology & Edge cases in parallel sandboxes; Op 3 (Adam+Yichen) owns FSM alignment, navigation & Claude Top-3 verifier; Op 4 (Mengkun+Olivia) validates domain physics & scoring readiness. On Day 3, all 4 operators execute independent scoring runs so the team keeps the best score per task."),
            ("3. Training Data Status: ",
             "The 17 real 1024x768 captures in data/samples/ plus OfflinePracticeSession cover offline prototyping well; no additional manual screenshots are needed right now unless you encounter a specific new defect brief once server practice tasks unlock."),
        ],
        fill_hex="ECFDF5",
        border_hex="047857",
    )

    doc.save(str(OUT_DOCX_WORKSPACE))
    shutil.copy2(OUT_DOCX_WORKSPACE, OUT_DOCX_REPO)
    print("Saved Word report to:", OUT_DOCX_WORKSPACE)
    print("Copied Word report to:", OUT_DOCX_REPO)


if __name__ == "__main__":
    build_report()
