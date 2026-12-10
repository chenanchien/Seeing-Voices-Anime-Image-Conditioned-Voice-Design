"""Fill panels 4-12 of the course poster template; panels 1-3 stay untouched.

    python3 docs/poster/make_figures.py data/poster docs/poster/fig
    python3 docs/poster/build_poster.py docs/poster/GenAI-Poster.pptx docs/poster/poster_draft.pptx

Numbers come from fig/numbers.json (written by make_figures.py), so a rerun keeps text and plots in step."""
import json
import re
import sys
from pathlib import Path

from lxml import etree
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.dml import MSO_LINE_DASH_STYLE
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

SRC, OUT = sys.argv[1], sys.argv[2]
FIG = Path(__file__).resolve().parent / "fig"
N = json.load(open(FIG / "numbers.json"))
T = N["table"]

INK = RGBColor(0x22, 0x22, 0x22)
MUTED = RGBColor(0x66, 0x66, 0x66)
ACCENT = RGBColor(0x1F, 0x5F, 0x8B)      # section labels, table header
TINT = RGBColor(0xE8, 0xF0, 0xF6)        # callout boxes
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
FROZEN = RGBColor(0xE6, 0xE6, 0xE6)      # frozen pretrained models in diagrams
TRAINED = RGBColor(0xCF, 0xE0, 0xF0)     # trained parts in diagrams
METHOD = {"B1": RGBColor(0x9A, 0x9A, 0x9A), "B2": RGBColor(0x2A, 0x9D, 0x8F),
          "M1": RGBColor(0xE0, 0x7A, 0x3F), "M2": RGBColor(0x5B, 0x5E, 0xA6)}

prs = Presentation(SRC)


def text(slide, x, y, w, h, paras, size=18, anchor=MSO_ANCHOR.TOP, align=PP_ALIGN.LEFT):
    """paras: list of str or (str, dict) where dict may set bold/italic/color/size/bullet/after,
    or a list of (str, dict) runs for one paragraph with mixed styles."""
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    for m in ("margin_left", "margin_right", "margin_top", "margin_bottom"):
        setattr(tf, m, Inches(0.04))
    for i, p in enumerate(paras):
        runs = p if isinstance(p, list) else [p]
        runs = [(r, {}) if isinstance(r, str) else r for r in runs]
        o0 = runs[0][1]
        para = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        para.alignment = o0.get("align", align)
        para.space_after = Pt(o0.get("after", 6))
        for k, (s, o) in enumerate(runs):
            r = para.add_run()
            r.text = ("•  " if k == 0 and o0.get("bullet") else "") + s
            r.font.name = "Arial"
            r.font.size = Pt(o.get("size", o0.get("size", size)))
            r.font.bold = o.get("bold", False)
            r.font.italic = o.get("italic", False)
            r.font.color.rgb = o.get("color", INK)
    return tb


def title(slide, s, n=None):
    if n is not None:
        c = slide.shapes.add_shape(MSO_SHAPE.OVAL, Inches(0.4), Inches(0.42), Inches(0.56), Inches(0.56))
        c.fill.solid()
        c.fill.fore_color.rgb = ACCENT
        c.line.fill.background()
        c.shadow.inherit = False
        tf = c.text_frame
        for m in ("margin_left", "margin_right", "margin_top", "margin_bottom"):
            setattr(tf, m, 0)
        tf.vertical_anchor = MSO_ANCHOR.MIDDLE
        p = tf.paragraphs[0]
        p.alignment = PP_ALIGN.CENTER
        r = p.add_run()
        r.text = str(n)
        r.font.name = "Arial"
        r.font.size = Pt(22)
        r.font.bold = True
        r.font.color.rgb = WHITE
    text(slide, 1.05, 0.3, 9.55, 0.8, [(s, {"size": 33})], align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)


def box(slide, x, y, w, h, s, fill=FROZEN, size=14, color=INK, bold=False, shape=MSO_SHAPE.ROUNDED_RECTANGLE,
        dash=False, line=None):
    sh = slide.shapes.add_shape(shape, Inches(x), Inches(y), Inches(w), Inches(h))
    if shape == MSO_SHAPE.ROUNDED_RECTANGLE:
        sh.adjustments[0] = 0.12
    if fill is None:
        sh.fill.background()
    else:
        sh.fill.solid()
        sh.fill.fore_color.rgb = fill
    if line is None:
        sh.line.fill.background()
    else:
        sh.line.color.rgb = line
        sh.line.width = Pt(1.25)
        if dash:
            sh.line.dash_style = MSO_LINE_DASH_STYLE.DASH
    sh.shadow.inherit = False
    tf = sh.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    for m in ("margin_left", "margin_right", "margin_top", "margin_bottom"):
        setattr(tf, m, Inches(0.04))
    for i, line_s in enumerate(s.split("\n")):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = PP_ALIGN.CENTER
        r = p.add_run()
        r.text = line_s
        r.font.name = "Arial"
        r.font.size = Pt(size if i == 0 else size - 2)
        r.font.bold = bold and i == 0
        r.font.color.rgb = color if i == 0 else MUTED
    return sh


def arrow(slide, x1, y1, x2, y2, color=MUTED, dash=False, width=1.75):
    c = slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(x1), Inches(y1), Inches(x2), Inches(y2))
    c.line.color.rgb = color
    c.line.width = Pt(width)
    if dash:
        c.line.dash_style = MSO_LINE_DASH_STYLE.DASH
    ln = c.line._get_or_add_ln()
    tail = etree.SubElement(ln, "{http://schemas.openxmlformats.org/drawingml/2006/main}tailEnd")
    tail.set("type", "triangle")
    tail.set("w", "med")
    tail.set("len", "med")
    return c


def picture(slide, name, x, y, w=None, h=None):
    return slide.shapes.add_picture(str(FIG / name), Inches(x), Inches(y),
                                    Inches(w) if w else None, Inches(h) if h else None)


def callout(slide, x, y, w, h, paras, size=17):
    sh = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    sh.adjustments[0] = 0.08
    sh.fill.solid()
    sh.fill.fore_color.rgb = TINT
    sh.line.fill.background()
    sh.shadow.inherit = False
    text(slide, x + 0.15, y + 0.08, w - 0.3, h - 0.16, paras, size=size, anchor=MSO_ANCHOR.MIDDLE)


def table(slide, x, y, w, rows, col_w, size=15, highlight=(), bold_cells=(), left=False, zebra=False):
    nr, nc = len(rows), len(rows[0])
    t = slide.shapes.add_table(nr, nc, Inches(x), Inches(y), Inches(w), Inches(0.4 * nr)).table
    for j, cw in enumerate(col_w):
        t.columns[j].width = Inches(cw)
    for i, row in enumerate(rows):
        for j, v in enumerate(row):
            c = t.cell(i, j)
            c.margin_left = c.margin_right = Inches(0.05)
            c.fill.solid()
            c.fill.fore_color.rgb = ACCENT if i == 0 else (TINT if i in highlight or (zebra and i % 2 == 0) else WHITE)
            p = c.text_frame.paragraphs[0]
            p.alignment = PP_ALIGN.LEFT if (j == 0 or (left and i > 0)) else PP_ALIGN.CENTER
            r = p.add_run()
            r.text = v
            r.font.name = "Arial"
            r.font.size = Pt(size)
            r.font.bold = i == 0 or (i, j) in bold_cells
            r.font.color.rgb = WHITE if i == 0 else INK
    return t


def label(s, color=ACCENT):
    return (s, {"bold": True, "color": color, "size": 20, "after": 4})


def b(s, size=16, after=6, **o):
    """A bullet paragraph; method names (B1, B2, M1, M2) take their chart color."""
    runs = []
    for k, part in enumerate(re.split(r"\b(B1|B2|M1|M2)\b", s)):
        if not part:
            continue
        ro = {"size": size, **o}
        if part in METHOD:
            ro.update(bold=True, color=METHOD[part])
        runs.append((part, ro))
    runs[0][1].update(bullet=True, after=after)
    return runs


def notes(slide, s):
    slide.notes_slide.notes_text_frame.text = s


def card(slide, x, y, w, h, head, body):
    sh = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    sh.adjustments[0] = 0.08
    sh.fill.solid()
    sh.fill.fore_color.rgb = WHITE
    sh.line.color.rgb = RGBColor(0xC8, 0xC8, 0xC8)
    sh.line.width = Pt(1)
    sh.shadow.inherit = False
    text(slide, x + 0.08, y + 0.06, w - 0.16, h - 0.12,
         [(head, {"bold": True, "size": 14, "after": 2}), (body, {"size": 13, "color": MUTED})])


S = prs.slides
f0, sp, rt, mt, pref = N["f0"], N["spread"], N["rating"], N["matching"], N["preference"]

# ---- 4: motivation, task, related work -------------------------------------
s = S[3]
title(s, "Can We Hear a Character in Its Art?", 1)
text(s, 0.5, 1.3, 5.6, 2.1, [
    label("Task"),
    ("Official anime illustrations in, Japanese speech in a fitting voice out", {"size": 20}),
])
text(s, 0.5, 3.15, 5.6, 2.6, [
    label("Questions"),
    b("RQ1  Does putting the art into words lose voice information?", 17, 4),
    b("RQ2  Can new mappers avoid the \"average voice\"?", 17, 4),
    b("RQ3  Do listeners agree with the metrics?", 17, 0),
])
picture(s, "hero.png", 6.3, 1.25, h=4.5)
text(s, 0.5, 5.85, 10.0, 0.45, [("Related work: faces → voices, never drawn characters",
                                 {"bold": True, "size": 17, "color": ACCENT})])
for i, (h, bd) in enumerate([
        ("Face2Speech (2020)", "face → speaker embedding for a frozen TTS; our design"),
        ("Muñoz-Romero et al. (2026)", "MSE regression over-smooths to an average voice"),
        ("Face2VoiceSync (2025)", "samples many plausible voices per face; motivates M2"),
        ("Qwen3-TTS VoiceDesign (2026)", "speaks in a voice described by text; our B1")]):
    card(s, 0.5 + i * 2.53, 6.35, 2.42, 1.65, h, bd)
notes(s, "Goal: give a drawn character a voice that fits, from its official art only. "
         "Example: for Miyako (Blue Archive) the real voice has median pitch 334 Hz and our M2 voice 317 Hz; "
         "for the Phantom (FGO) 115 vs 117 Hz. Prior work maps real faces to voices (Face2Speech, Face-TTS) and "
         "warns that MSE regression collapses to an average voice (Munoz-Romero et al.); V2C dubs animation but "
         "takes the voice from reference audio. Nobody infers a voice from drawn art.")

# ---- 5: dataset and metrics ------------------------------------------------
s = S[4]
title(s, "2,571 Characters From 10 Games", 2)
stats = [("2,571", "characters"), ("361 h", "voice clips"), ("11,418", "illustrations"), ("849", "voice actors")]
for i, (n, l) in enumerate(stats):
    x = 0.5 + i * 2.55
    text(s, x, 1.2, 2.4, 0.8, [(n, {"size": 40, "bold": True, "color": ACCENT})], align=PP_ALIGN.CENTER)
    text(s, x, 1.95, 2.4, 0.45, [(l, {"size": 16, "color": MUTED})], align=PP_ALIGN.CENTER)
picture(s, "games.png", 0.45, 2.7, w=5.1)
text(s, 0.5, 6.3, 5.1, 1.7, [
    ("Train 2,015 · val 257 · test 254 characters", {"size": 16, "bold": True, "after": 4}),
    ("Gender from sources or labeled by hand", {"size": 15, "color": MUTED}),
])
text(s, 5.9, 2.6, 4.6, 0.45, [label("How we score a voice")])
ex, ey = 5.9, 3.15
box(s, ex, ey, 1.5, 0.75, "generated\nspeech", fill=WHITE, line=MUTED, size=13)
box(s, ex + 1.8, ey, 1.35, 0.75, "WavLM-SV\nverifier", size=13, bold=True)
arrow(s, ex + 1.5, ey + 0.375, ex + 1.8, ey + 0.375)
box(s, ex + 3.45, ey - 0.25, 1.15, 0.55, "own voice", fill=TINT, line=ACCENT, size=12, bold=True)
box(s, ex + 3.45, ey + 0.45, 1.15, 0.55, "253 others", fill=WHITE, line=MUTED, size=12)
arrow(s, ex + 3.15, ey + 0.375, ex + 3.45, ey + 0.025)
arrow(s, ex + 3.15, ey + 0.375, ex + 3.45, ey + 0.725)
text(s, 5.9, 4.35, 4.6, 3.7, [
    [("SECS  ", {"bold": True, "size": 17}), ("similarity to the character's real voice", {"size": 16})],
    [("Top-5  ", {"bold": True, "size": 17}), ("is the right character among the 5 closest?", {"size": 16})],
    [("Gender, F0 r  ", {"bold": True, "size": 17}), ("coarse traits", {"size": 16})],
    [("CER  ", {"bold": True, "size": 17}), ("intelligibility (Whisper)", {"size": 16})],
    [("Listening test  ", {"bold": True, "size": 17}), ("does it fit the art?", {"size": 16})],
])
notes(s, "Voice lines, official art and cast lists from public game wikis, crawled politely (robots.txt, at least "
         "1 s per request). We removed characters with several voice actors and those with fewer than 5 usable "
         "clips, leaving 2,526 characters (2,181 female, 319 male). Test characters are tagged seen/unseen: does "
         "their voice actor also voice a training character? Scoring uses a speaker verifier independent of the "
         "TTS: each utterance is compared with the mean of 5 real clips of its character (SECS) and with all 253 "
         "other test characters (gap, retrieval). Every utterance is scored on its own, then averaged.")

# ---- 6: approach overview --------------------------------------------------
s = S[5]
title(s, "Freeze the TTS, Learn the Mapping", 3)
y0 = 1.55
box(s, 0.45, y0, 1.45, 1.1, "Illustrations\nofficial art", fill=WHITE, line=MUTED, size=14)
box(s, 2.25, y0, 1.7, 1.1, "CLIP ViT-L/14\nfrozen", size=15, bold=True)
box(s, 4.35, y0, 1.75, 1.1, "Mapper\ntrained", fill=TRAINED, size=16, bold=True, line=ACCENT)
box(s, 6.5, y0, 1.75, 1.1, "Qwen3-TTS\nfrozen", size=15, bold=True)
box(s, 8.65, y0, 1.85, 1.1, "Speech\nin the voice", fill=WHITE, line=MUTED, size=14)
for x1, x2, lab in ((1.9, 2.25, ""), (3.95, 4.35, "z_c"), (6.1, 6.5, "ŝ"), (8.25, 8.65, "")):
    arrow(s, x1, y0 + 0.55, x2, y0 + 0.55)
    if lab:
        text(s, x1 - 0.1, y0 + 0.05, x2 - x1 + 0.2, 0.4, [(lab, {"size": 14, "italic": True, "color": MUTED})],
             align=PP_ALIGN.CENTER)
text(s, 4.2, y0 + 1.15, 2.05, 0.4, [("B2 / M1 / M2", {"size": 14, "bold": True, "color": ACCENT})],
     align=PP_ALIGN.CENTER)
box(s, 6.5, y0 + 1.55, 1.75, 0.6, "Japanese text", fill=WHITE, line=MUTED, size=13)
arrow(s, 7.375, y0 + 1.55, 7.375, y0 + 1.1)
yb = y0 + 2.5
box(s, 2.25, yb, 3.85, 0.75, "B1: Qwen3-VL describes the art in words", fill=WHITE, line=METHOD["B1"], size=13,
    dash=True)
box(s, 6.5, yb, 1.75, 0.75, "VoiceDesign\nfrozen", size=13, bold=True)
arrow(s, 1.175, y0 + 1.1, 2.25, yb + 0.375, dash=True)
arrow(s, 6.1, yb + 0.375, 6.5, yb + 0.375, dash=True)
arrow(s, 8.25, yb + 0.375, 9.575, y0 + 1.1, dash=True)
text(s, 0.5, 5.2, 5.0, 2.8, [
    label("Idea"),
    b("Only a small mapper is trained, on precomputed embeddings", 17),
    b("Target: the character's mean speaker embedding", 17),
])
text(s, 5.8, 5.2, 4.7, 2.8, [
    label("Baselines"),
    b("Oracle: real speaker embedding", 17),
    b("B1: art → words → voice", 17),
    b("B2: MLP regression (MSE)", 17),
])
notes(s, "Image encoder (CLIP ViT-L/14) and TTS (Qwen3-TTS) stay frozen; z_c is the mean CLIP embedding of a "
         "character's illustrations, v_c the mean Qwen3-TTS speaker embedding of its clips, kept at native scale. "
         "Oracle feeds the real v_c and shows how much the embedding interface can carry. B1 needs no training: "
         "Qwen3-VL-2B looks at up to three illustrations and writes an English voice description (age, pitch, "
         "timbre, pace) without naming the character, and Qwen3-TTS VoiceDesign speaks from it. B1 therefore tests "
         "whether routing the same image through words loses information. B2 is a 2-layer MLP "
         "(768-128-2048) trained with MSE, following Face2Speech.")

# ---- 7: our methods --------------------------------------------------------
s = S[6]
title(s, "M1 Separates Voices, M2 Samples Them", 4)
text(s, 0.5, 1.25, 4.85, 0.5, [label("M1  Contrastive mapper", METHOD["M1"])])
text(s, 5.65, 1.25, 4.85, 0.5, [label("M2  Diffusion prior", METHOD["M2"])])
gx, gy, cell = 1.55, 2.15, 0.42
for i in range(5):
    for j in range(5):
        box(s, gx + j * cell, gy + i * cell, cell - 0.04, cell - 0.04, "", shape=MSO_SHAPE.RECTANGLE,
            fill=METHOD["M1"] if i == j else FROZEN)
text(s, gx - 1.05, gy + 0.65, 1.0, 0.9, [("images", {"size": 14, "color": MUTED})], align=PP_ALIGN.RIGHT)
text(s, gx, gy - 0.38, 5 * cell, 0.35, [("voices", {"size": 14, "color": MUTED})], align=PP_ALIGN.CENTER)
text(s, gx + 5 * cell + 0.15, gy + 0.45, 1.5, 1.3, [("match the right voice, push others away",
                                                   {"size": 14, "color": MUTED})])
mx, my = 5.65, 2.85
box(s, mx, my, 1.0, 0.9, "noise", fill=WHITE, line=MUTED, size=14)
box(s, mx + 1.35, my, 1.55, 0.9, "denoiser", fill=TRAINED, line=ACCENT, size=15, bold=True)
box(s, mx + 3.25, my, 1.6, 0.9, "voice\nembedding", fill=WHITE, line=METHOD["M2"], size=14)
arrow(s, mx + 1.0, my + 0.45, mx + 1.35, my + 0.45)
arrow(s, mx + 2.9, my + 0.45, mx + 3.25, my + 0.45)
text(s, mx + 0.9, my + 0.95, 2.45, 0.4, [("repeat 50 denoising steps", {"size": 13, "color": MUTED})], align=PP_ALIGN.CENTER)
box(s, mx + 1.35, my - 0.8, 1.55, 0.5, "image", fill=WHITE, line=MUTED, size=13)
arrow(s, mx + 2.125, my - 0.3, mx + 2.125, my)
text(s, 0.5, 4.5, 4.85, 1.3, [
    b("Actor-aware InfoNCE + cosine + MSE", 17),
    b("Tell characters apart, stay usable by the TTS", 17),
])
text(s, 5.65, 4.5, 4.85, 1.3, [
    b("One picture, many voices: learn the distribution", 17),
    b("Trained on 94,419 per-clip embeddings", 17),
])
for x, col, rows_ in ((0.5, METHOD["M1"], [("Model", "MLP 768 → 1024 → 2048"),
                                           ("Loss", "τ = 0.07, weights 1 : 1 : 1"),
                                           ("Negatives", "same-actor pairs masked"),
                                           ("Train", "AdamW 1e-4, batch 64"),
                                           ("Select", "early stop on val MRR")]),
                      (5.65, METHOD["M2"], [("Denoiser", "4 residual blocks, width 512"),
                                            ("Image", "concat + FiLM, dropped 10%"),
                                            ("Diffusion", "v-prediction, cosine, 1,000 steps"),
                                            ("Train", "AdamW 1e-4, batch 64, char-balanced"),
                                            ("Sample", "50-step DDIM (η = 1), w = 1")])):
    sh = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(5.85), Inches(4.85), Inches(2.15))
    sh.adjustments[0] = 0.06
    sh.fill.solid()
    sh.fill.fore_color.rgb = RGBColor(0xF4, 0xF4, 0xF4)
    sh.line.fill.background()
    sh.shadow.inherit = False
    text(s, x + 0.15, 5.92, 4.6, 0.35, [("Setup", {"bold": True, "size": 14, "color": col})])
    for k, (kk, vv) in enumerate(rows_):
        text(s, x + 0.15, 6.27 + k * 0.33, 1.15, 0.33, [(kk, {"size": 13, "color": MUTED})])
        text(s, x + 1.3, 6.27 + k * 0.33, 3.45, 0.33, [(vv, {"size": 13})])
notes(s, "M1: MLP 768-1024-2048. Loss = actor-aware InfoNCE over the batch (temperature 0.07; off-diagonal pairs "
         "with the same voice actor are masked out as negatives, since their voices are legitimately similar) + "
         "cosine + magnitude-aware MSE to v_c, weights 1/1/1. AdamW, lr 1e-4, weight decay 0.01, batch 64, up to "
         "100 epochs, early stopping on validation MRR. "
         "M2 (V7): a diffusion prior over Qwen speaker embeddings. Input: the mean frozen CLIP ViT-L/14 embedding "
         "(768-d) of all usable images of the character; target: the 2,048-d Qwen speaker embedding of each clip. "
         "Trained on 94,419 per-clip embeddings from 2,016 training characters. Denoiser: 4 residual blocks, hidden "
         "512, timestep embedding 128, image injected by concatenation plus FiLM. v-prediction, cosine schedule with "
         "zero-terminal SNR, 1,000 training timesteps, condition dropout 0.1, no other dropout. AdamW lr 1e-4, "
         "weight decay 0.01, batch 64, gradient clipping 1.0, character-balanced sampling with replacement, 16,384 "
         "samples (256 updates) per epoch, seed 42. Validation every 5 epochs on a generated-embedding score "
         "(centered cosine + 0.1 MRR - 0.1 raw-norm MAPE - 0.1 residual-norm MAPE); best at epoch 5, training "
         "stopped at epoch 55 (patience 10 checks, max 100). Sampling: 50-step stochastic DDIM (eta = 1), guidance "
         "w = 1 (plain conditional prediction, no amplification), one embedding per character (K = 1, base seed "
         "101); the five test sentences share that embedding. The selected checkpoint passed the image-conditioning "
         "and retrieval checks but exceeded our centered-norm error threshold (27.9% vs 25%), so it did not pass "
         "every internal validation criterion.")

# ---- 8: objective results --------------------------------------------------
s = S[7]
title(s, "Words Keep Coarse Traits, M1 Keeps Detail", 5)
picture(s, "results.png", 0.5, 1.3, w=10.0)
text(s, 0.5, 4.6, 10.0, 2.6, [
    b(f"B1 (words) has the best similarity ({T['B1']['secs']:.3f}) and gender ({T['B1']['gender_acc']:.0f}%)", 18, 8),
    b(f"M1 (image) retrieves and tracks pitch best: top-5 {T['M1']['top5']:.1f}%, F0 r {T['M1']['f0_corr']:.2f}", 18, 8),
    b(f"Unseen voice actors: M2 drops least ({T['M2']['secs_seen']:.3f} → {T['M2']['secs_unseen']:.3f}), "
      f"B2 most ({T['B2']['secs_seen']:.3f} → {T['B2']['secs_unseen']:.3f})", 18, 0),
])
text(s, 0.5, 7.3, 10.0, 0.7, [(f"254 test characters, one sentence of similar length per method. Chance top-5 = 2%. "
                               f"All methods: gender ≥ 96%, CER < 0.4%.", {"size": 12, "color": MUTED})])
notes(s, "All methods use the same protocol. B1/B2 were synthesized on one 25-character sentence; M1/M2 on five "
         "sentences, of which we compare the 22-character one (p03). Averaged over all five, M1/M2 score "
         f"{N['m1m2_five_prompt_mean']['M1']:.3f}/{N['m1m2_five_prompt_mean']['M2']:.3f}, pulled down by the "
         "4-character line 'ohayou'; longer lines score 0.90-0.91. Oracle reaches 0.955 SECS and 40% top-5, so the "
         "embedding interface can carry identity; the mappers recover gender and part of pitch but little identity. "
         f"Gap (own minus others): M1 {T['M1']['gap']:.3f}, B1 {T['B1']['gap']:.3f}, M2 {T['M2']['gap']:.3f}, "
         f"B2 {T['B2']['gap']:.3f}.")

# ---- 9: listening test ----------------------------------------------------
s = S[8]
title(s, "Listeners Rate B2 and M2 Highest", 6)
text(s, 0.5, 1.2, 10.0, 0.9, [
    (f"Blind test: rate how well each voice fits the art (1–5), and match a voice to 1 of 3 characters. "
     f"{N['listeners']} listeners, 48 + 35 characters.", {"size": 16}),
])
picture(s, "ratings.png", 0.45, 2.2, w=5.2)
picture(s, "matching.png", 5.95, 2.3, w=4.55)
text(s, 0.5, 5.65, 10.0, 1.7, [
    b(f"M1 fails on male characters ({rt['male_M1']['mean']:.1f} / 5)", 18, 8),
    b(f"M2 voices point to the right character {mt['M2']['acc']:.0f}% of the time (chance 33%)", 18, 0),
])
text(s, 0.5, 7.4, 10.0, 0.6, [("Bars: 95% bootstrap CI. Real voices only in matching, so they do not anchor ratings. "
                               "Listening-test B2: ridge re-fit of the same mapping.", {"size": 12, "color": MUTED})])
notes(s, f"Rating: each page shows one character image and its B2, M1 and M2 voices in random order; "
         f"{N['items_rated']} pages, {N['ratings_n']} ratings. Matching uses 35 other characters so listeners do "
         f"not remember voice-image pairs; each trial plays one voice (B2, M1, M2 or the real one) and shows three "
         f"same-gender characters. Both listeners are on our team; one speaks Japanese and knows these games, which "
         f"makes matching real voices easier. Small samples: treat as indicative.")

# ---- 10: error analysis ----------------------------------------------------
s = S[9]
title(s, "Why: B2 Plays Safe, M1 Collapses on Males", 7)
text(s, 0.5, 1.2, 5.0, 0.4, [("Pitch of each test character's voice", {"size": 15, "bold": True})])
picture(s, "f0.png", 0.45, 1.6, w=5.0)
text(s, 5.8, 1.2, 4.7, 0.4, [("Voice variety across characters (female)", {"size": 15, "bold": True})])
picture(s, "spread.png", 5.8, 1.6, w=4.7)
picture(s, "spread_bar.png", 5.8, 3.6, w=4.7)
text(s, 0.5, 5.4, 10.0, 2.6, [
    b(f"B2 regresses to an average voice: least varied ({sp['B2']:.3f} vs real {sp['Real']:.3f})", 18, 8),
    b(f"M1 puts nearly every male at ~{f0['male_M1']['median']:.0f} Hz (real {f0['male_Real']['median']:.0f} Hz)", 18, 8),
    b("Safe voices are rarely judged wrong, so ratings reward B2", 18, 0),
])
notes(s, f"Pitch spread (female, SD): real {f0['female_Real']['sd']:.0f} Hz, B2 {f0['female_B2']['sd']:.0f}, "
         f"M2 {f0['female_M2']['sd']:.0f}, M1 {f0['female_M1']['sd']:.0f}. Male medians: real "
         f"{f0['male_Real']['median']:.0f}, M2 {f0['male_M2']['median']:.0f}, B2 {f0['male_B2']['median']:.0f}, "
         f"M1 {f0['male_M1']['median']:.0f} Hz (SD {f0['male_M1']['sd']:.0f}). Only 13% of characters are male, so "
         f"M1's contrastive objective has few male examples to separate. M2 matches the real pitch distribution "
         f"best. Variety = mean cosine between different characters' generated voices (WavLM), lower is more "
         f"varied; M1 is the most varied overall ({sp['M1']:.3f}).")

# ---- 11: conclusion --------------------------------------------------------
s = S[10]
title(s, "Conclusions", 8)
best = max(pref, key=pref.get)
text(s, 0.5, 1.2, 3.4, 0.45, [("Listeners' favorite voice", {"size": 15, "bold": True})], align=PP_ALIGN.CENTER)
picture(s, "preference.png", 0.85, 1.65, w=2.7)
text(s, 0.5, 4.4, 3.4, 0.6, [(f"Share of {N['preference_pages']} pages where each method got the top rating",
                              {"size": 12, "color": MUTED})], align=PP_ALIGN.CENTER)
text(s, 4.2, 1.2, 6.3, 3.9, [
    b("Art gives gender and pitch; exact identity stays hard", 18, 10),
    b("RQ1: words keep coarse traits, the image keeps more detail: use both", 18, 10),
    b("RQ2–3: M1 and M2 avoid the average voice, yet listeners still favor safe B2", 18, 0),
])
callout(s, 0.5, 4.95, 10.0, 0.75, [
    [("Try it and help us!  ", {"bold": True, "size": 16}),
     ("Rate a few voices on the laptop or phone next to this poster.", {"size": 16})],
], size=16)
text(s, 0.5, 5.85, 4.8, 2.2, [
    label("Limitations"),
    b("One official voice is not the only right answer", 15, 3),
    b("B1 text comes from the art, coarser than a creator's profile", 15, 3),
    b(f"{N['listeners']} listeners, both on our team", 15, 3),
    b("M2 checkpoint missed one internal check (centered-norm error 27.9% > 25%)", 15, 0),
])
text(s, 5.6, 5.85, 4.9, 2.2, [
    label("Next"),
    b("Condition on art and profile text together", 15, 3),
    b("Anime-tuned image encoder", 15, 3),
    b("Fine-tune the TTS (LoRA)", 15, 0),
])
notes(s, f"Preference: on each rating page, the method with the highest rating wins (ties split): "
         f"B2 {pref['B2']:.0f}%, M2 {pref['M2']:.0f}%, M1 {pref['M1']:.0f}%. Both listeners also gave B2 the highest "
         f"mean. Answers from the poster session are saved separately and will go into the final report.")

# ---- 12: human work and AI use ---------------------------------------------
s = S[11]
title(s, "Human Work and AI Use", 9)
text(s, 0.5, 1.15, 10.0, 0.75, [("We chose the task, data rules, splits, metrics and every conclusion. AI wrote code "
                                 "and drafts that we reviewed and tested.", {"size": 16})])
rows = [["Part", "Done by people", "AI assistance", "How we verified"],
        ["Dataset", "Kevin: sources, eligibility rules, splits; gender labels by hand",
         "Claude Code: crawlers, cleaning, embeddings", "Clip-ID collisions caught; split counts reproduced"],
        ["Baselines", "Tianxiang: Seed-TTS replication, B1, B2",
         "ChatGPT / Codex: implementation, debugging", "WER replicated (2.95%); no character names in B1 text"],
        ["M1 / M2", "Po-Wei: design and training",
         "ChatGPT / Codex: integration, debugging, checkpoint recovery", "Selected on validation; outputs re-scored by us"],
        ["Evaluation", "Kevin: protocol, listening test design",
         "Claude Code: scoring code, survey page, figures", "All outputs re-scored with one protocol; blind listening"],
        ["Poster", "All: claims and wording",
         "Claude: drafting and layout", "Every number generated from result files"]]
table(s, 0.5, 2.0, 10.0, rows, [1.35, 3.05, 2.8, 2.8], size=15, left=True, zebra=True)
notes(s, "Verification details: an independent re-scoring of all outputs agreed with the reported SECS (within "
         "0.01) and found that padding mixed-length clips in one WavLM batch distorts embeddings, so we embed one "
         "file at a time; all 254 B1 descriptions were searched for character and game names (none found); team "
         "members listened to outputs before the blind test.")

prs.save(OUT)
