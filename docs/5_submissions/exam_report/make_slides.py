"""Builds LipScribe_Final_Presentation.pptx from docs/4_templates/PPT Template [Autosaved].pptx.
  python docs/5_submissions/exam_report/make_slides.py      (needs python-pptx)"""
from pathlib import Path
from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE, XL_LEGEND_POSITION, XL_LABEL_POSITION
from pptx.enum.dml import MSO_LINE_DASH_STYLE
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Inches as I, Pt

R = Path(__file__).resolve().parents[3]; F = Path(__file__).parent / "figures"
p = Presentation(str(R / "docs/4_templates/PPT Template [Autosaved].pptx"))
C = lambda h: RGBColor.from_string(h)
B, P, Y, G, INK, NAVY, PALE = C("1F5FBF"), C("D6004F"), C("B88400"), C("9AA1AB"), C("1E2530"), C("0B3D91"), C("E8EEF8")
MUTE = C("4A5360")
L = {l.name: l for l in p.slide_layouts}

ids = p.slides._sldIdLst                      # drop the template's own slides, keep its layouts
for s in list(ids):
    p.part.drop_rel(s.rId); ids.remove(s)


def slide(title, notes, layout="Title Only"):
    s = p.slides.add_slide(L[layout]); s.shapes.title.text = title
    t = s.shapes.title.text_frame; t.word_wrap = True
    for r in t.paragraphs[0].runs:
        r.font.size = Pt(28)
    if layout == "Title Only":
        s.shapes.title.left, s.shapes.title.top, s.shapes.title.width, s.shapes.title.height = I(.92), I(.4), I(9.6), I(1.2)
    s.notes_slide.notes_text_frame.text = notes
    return s


def text(s, x, y, w, h, paras, size=18, color=INK, bold=False, align=None, anchor=MSO_ANCHOR.TOP, gap=6, name="Text"):
    b = s.shapes.add_textbox(I(x), I(y), I(w), I(h)); b.name = name; t = b.text_frame; t.word_wrap = True; t.vertical_anchor = anchor
    t.margin_left = t.margin_right = I(.05); t.margin_top = t.margin_bottom = I(.03)
    for i, q in enumerate(paras if isinstance(paras, list) else [paras]):
        a = t.paragraphs[0] if i == 0 else t.add_paragraph(); a.space_after = Pt(gap)
        if align: a.alignment = align
        for k, part in enumerate(q.split("**")):
            if part:
                r = a.add_run(); r.text = part; r.font.size = Pt(size); r.font.color.rgb = color; r.font.bold = bold or k % 2 == 1
    return b


def box(s, x, y, w, h, txt, size=14, fill=PALE, line=NAVY, color=INK, bold=False, dash=False, shape=MSO_SHAPE.ROUNDED_RECTANGLE):
    b = s.shapes.add_shape(shape, I(x), I(y), I(w), I(h)); b.fill.solid(); b.fill.fore_color.rgb = fill; b.line.color.rgb = line; b.line.width = Pt(1.25); b.shadow.inherit = False
    if dash: b.line.dash_style = MSO_LINE_DASH_STYLE.DASH
    t = b.text_frame; t.word_wrap = True; t.vertical_anchor = MSO_ANCHOR.MIDDLE; t.margin_left = t.margin_right = I(.06); t.margin_top = t.margin_bottom = I(.03)
    for i, q in enumerate(txt.split("\n")):
        a = t.paragraphs[0] if i == 0 else t.add_paragraph(); a.alignment = PP_ALIGN.CENTER
        r = a.add_run(); r.text = q; r.font.size = Pt(size); r.font.color.rgb = color; r.font.bold = bold
    return b


def arrow(s, a, b, sa=3, sb=1):
    c = s.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, 0, 0, 0, 0); c.begin_connect(a, sa); c.end_connect(b, sb); c.line.color.rgb = NAVY; c.line.width = Pt(1.5)
    ln = c.line._get_or_add_ln(); e = ln.makeelement(qn("a:tailEnd"), {"type": "triangle"}); ln.append(e)


def table(s, x, y, w, rows, widths, size=14, rowh=.42, boldrows=()):
    g = s.shapes.add_table(len(rows), len(rows[0]), I(x), I(y), I(w), I(rowh * len(rows))); t = g.table
    for j, q in enumerate(widths): t.columns[j].width = I(q)
    for i, row in enumerate(rows):
        t.rows[i].height = I(rowh)
        for j, v in enumerate(row):
            c = t.cell(i, j); c.margin_top = c.margin_bottom = I(.03); c.margin_left = c.margin_right = I(.08); c.vertical_anchor = MSO_ANCHOR.MIDDLE
            c.fill.solid(); c.fill.fore_color.rgb = NAVY if i == 0 else (PALE if i % 2 == 0 else C("FFFFFF"))
            r = c.text_frame.paragraphs[0].add_run(); r.text = v; r.font.size = Pt(size); r.font.bold = i == 0 or i in boldrows; r.font.color.rgb = C("FFFFFF") if i == 0 else INK


def line(s, x, y, w, h, cats, series, ymax=None, ytitle="WER (%)"):
    d = CategoryChartData(); d.categories = cats
    for n, v, *_ in series: d.add_series(n, v)
    ch = s.shapes.add_chart(XL_CHART_TYPE.LINE_MARKERS, I(x), I(y), I(w), I(h), d).chart
    style(ch, ymax, ytitle, len(series) > 1)
    ch.category_axis.has_title = True; at(ch.category_axis.axis_title, "SNR (dB)")
    for q, (n, v, col, dash) in zip(ch.plots[0].series, series):
        q.smooth = False; q.format.line.color.rgb = col; q.format.line.width = Pt(2.5)
        if dash: q.format.line.dash_style = MSO_LINE_DASH_STYLE.DASH
        q.marker.size = 8; q.marker.format.fill.solid(); q.marker.format.fill.fore_color.rgb = col; q.marker.format.line.color.rgb = col
        if col == G: continue
        dl = q.points[len(v) - 1].data_label; dl.has_text_frame = True; dl.text_frame.text = "%g" % v[-1]; dl.position = XL_LABEL_POSITION.ABOVE if dash or col == Y else XL_LABEL_POSITION.BELOW
        dl.text_frame.paragraphs[0].runs[0].font.size = Pt(13); dl.text_frame.paragraphs[0].runs[0].font.bold = True


def at(t, s):
    t.text_frame.text = s; r = t.text_frame.paragraphs[0].runs[0]; r.font.size = Pt(13); r.font.bold = False; r.font.name = "Trebuchet MS"


def style(ch, ymax, ytitle, legend):
    ch.font.size = Pt(13); ch.font.color.rgb = INK; ch.has_title = False; ch.has_legend = legend
    if legend: ch.legend.position = XL_LEGEND_POSITION.TOP; ch.legend.include_in_layout = False; ch.legend.font.size = Pt(13)
    v = ch.value_axis; v.minimum_scale = 0; v.major_gridlines.format.line.color.rgb = C("E1E4E9"); v.format.line.fill.background(); v.has_title = True; at(v.axis_title, ytitle)
    if ymax: v.maximum_scale = ymax


def bars(s, x, y, w, h, cats, series, ymax=None, ytitle="WER (%)", horizontal=False, fmt="0.0", colors=None, gap=60):
    d = CategoryChartData(); d.categories = cats
    for n, v, *_ in series: d.add_series(n, v)
    ch = s.shapes.add_chart(XL_CHART_TYPE.BAR_CLUSTERED if horizontal else XL_CHART_TYPE.COLUMN_CLUSTERED, I(x), I(y), I(w), I(h), d).chart
    style(ch, ymax, ytitle, len(series) > 1); pl = ch.plots[0]; pl.gap_width = gap; pl.overlap = -5; pl.has_data_labels = True
    pl.data_labels.number_format = fmt; pl.data_labels.number_format_is_linked = False; pl.data_labels.font.size = Pt(12); pl.data_labels.position = XL_LABEL_POSITION.OUTSIDE_END
    if horizontal: ch.category_axis.reverse_order = True; ch.value_axis.visible = False; ch.value_axis.has_major_gridlines = False; ch.value_axis.has_title = False
    for q, t in zip(pl.series, series):
        q.format.fill.solid(); q.format.fill.fore_color.rgb = t[2]
        if colors:
            for i, c in enumerate(colors):
                q.points[i].format.fill.solid(); q.points[i].format.fill.fore_color.rgb = c


def take(s, txt):
    text(s, .92, 6.28, 11.5, .6, txt, size=18, color=NAVY, bold=True, name="Takeaway")


# 1 -----------------------------------------------------------------------------------------------
s = slide("LipScribe: lip-assisted speech recognition for robust live captioning", "Speaker: Charis Opol. Introduce the six members and the question: can a caption stay readable when the room is too loud to hear the speaker?", "Title Slide")
for r in s.shapes.title.text_frame.paragraphs[0].runs: r.font.size = Pt(38)
s.placeholders[1].text = "Group 4: Charis Opol (b29654), Cole Rodney Migisha (b29657), Ainomugisha Faith (b27518), Lisa Lusinga Namugenyi (b30300), Wakisa Isabelle (b30311), Ansasire Nehum Naamaye (b29785)\nCSC3118 / CSC3218 Computer Vision and Deep Learning, Advent 2026"
for a in s.placeholders[1].text_frame.paragraphs:
    for r in a.runs: r.font.size = Pt(18)

# 2
s = slide("Captions fail in exactly the rooms where people need them", "Speaker: Charis Opol. Census numbers: UBOS 2024 Disability Monograph, section 2.3. Say clearly what we do not claim: no Ugandan-English test, no Luganda, no identification, no medical or legal use.")
for i, (n, t) in enumerate([("1.98 million", "people in Uganda aged 2+ with difficulty hearing (4.7 %, UBOS 2024)"), ("9.5 %", "GRID WER of our audio-only model at -5 dB, up from 2.0 % clean"), ("42.3 %", "TED WER of our audio-only model at -10 dB, up from 15.7 % clean")]):
    x = .92 + i * 3.9; box(s, x, 2.1, 3.6, 1.75, "", fill=PALE, line=PALE)
    text(s, x + .1, 2.17, 3.4, .7, n, 32, [NAVY, P, P][i], True, PP_ALIGN.CENTER); text(s, x + .15, 2.9, 3.3, .9, t, 16, align=PP_ALIGN.CENTER)
text(s, .92, 4.15, 5.6, 2, ["**For:** a deaf or hard-of-hearing student or worker", "**Task:** caption one English speaker, live or recorded", "**Idea:** noise corrupts sound, not lip movement"], 18)
text(s, 6.8, 4.15, 5.6, 2, ["**Not claimed:** two voices at once, local languages, Ugandan accents (not tested), identifying people, medical or legal records", "**Two-week plan:** audit, analysis rebuild, failure analysis and CPU timing done; live re-run, backup video, local speakers and camera tests open"], 16)
take(s, "Can the lips keep a caption readable when the sound cannot?")

# 3
s = slide("Data is split by speaker, title and talk, and the audit found two small faults", "Speaker: Ainomugisha Faith. Source: analysis/05_integrity_failures/summary.json. The 8 repeated TED rows do not move WER by one decimal. Be ready for TED terms: current terms require a written licence for machine-learning use, including academic; the repository records lecturer approval only. The TED train manifest and the noise list are not in git.")
table(s, .92, 2.0, 11.5, [["Source", "Size", "Split unit", "Licence"], ["GRID", "32,890 clips pass of 34,000", "Speaker: 26 / 3 / 4", "CC BY 4.0"], ["MUSAN noise", "930 files: 651 / 139 / 140", "Noise file", "CC BY 4.0"], ["Films and series", "1,268 clips (v2)", "Title", "Copyright; not redistributed"], ["TED talks", "37,337 clips, 1,985 talks", "Talk: 67 in test", "CC BY-NC-ND; ML use needs a licence"]], [2.1, 3.7, 2.4, 3.3], 15, .42)
text(s, .92, 4.5, 5.6, 1.7, ["**0** speakers, sentences or film titles shared across partitions", "**1.04** largest class imbalance in any GRID slot", "Only **7 to 8 %** of subtitle lines survive the face filters"], 17)
text(s, 6.8, 4.5, 5.6, 1.7, ["**Fault 1:** 8 of 1,094 TED test rows repeated; WER unchanged to one decimal", "**Fault 2:** 63 accepted clips lost to Face Mesh, so 3,998 test clips are scored, not 3,999"], 17)
take(s, "No unit leaks in what git lets us check. TED terms are our open legal risk.")

# 4
s = slide("Two models share one idea: a gate decides how far to trust the sound", "Speaker: Charis Opol. P4: 18.42 M parameters. e_miss is a learned vector standing in for a missing stream. ws_v5: the audio path is the frozen twin, the lip encoder is frozen, only the gate (bias 3 = 95 % sound) and one transformer layer train.")
text(s, .92, 1.95, 8, .4, "P4 for GRID sentences (18.4 M parameters)", 16, NAVY, True)
def arch(y, labs, frozen):
    a = box(s, .92, y, 1.9, .72, labs[0]); b = box(s, 3.2, y, 3.0, .72, labs[1], fill=C("FFFFFF") if frozen else PALE, dash=frozen)
    c = box(s, .92, y + .92, 1.9, .72, labs[2]); d = box(s, 3.2, y + .92, 3.0, .72, labs[3], fill=C("FFFFFF") if frozen else PALE, dash=frozen)
    e = box(s, 6.75, y + .42, 2.3, .82, labs[4]); f = box(s, 9.4, y + .42, 1.35, .82, labs[5], fill=P, line=P, color=C("FFFFFF"), bold=True) ; g = box(s, 11.1, y + .42, 1.35, .82, labs[6])
    arrow(s, a, b); arrow(s, c, d); arrow(s, b, e); arrow(s, d, e); arrow(s, e, f); arrow(s, f, g)
arch(2.35, ["Log-Mel sound", "Conv1d + BiLSTM\n(started from B1)", "Mouth crops 96x96", "3-D stem + ResNet-18\n+ BiLSTM (from B2 v2)", "Cross-attention\nboth ways", "Gate\nper frame", "CTC"], False)
text(s, .92, 4.17, 8, .4, "ws_v5 for real speech (dashed = frozen)", 16, NAVY, True)
arch(4.55, ["Waveform", "WavLM Base+\n(the audio-only twin)", "Crops, Auto-AVSR\nalignment", "Auto-AVSR\nlip encoder", "Project to\n768 channels", "Gate, starts\n95 % sound", "Transformer,\nCTC + LM"], True)
take(s, "ws_v5 starts as its audio-only twin and learns only what lips add.")

# 5
s = slide("On GRID, lips remove 44 to 51 % of the audio-only errors", "Speaker: Lisa Lusinga Namugenyi. Greedy decoding, 3,998 clips, four unseen speakers. At -5 dB the paired difference is -4.11 [-4.49, -3.74] by clip, and [-5.26, -2.97] if we resample speakers. Clean, by speaker: [-1.94, +0.05], so the clean gain is not certain for a new speaker. B3 v2 ties P4 when both streams exist.")
line(s, .8, 1.95, 6.5, 4.25, ["clean", "10", "5", "0", "-5"], [("B1, sound only", [1.96, 3.02, 3.79, 5.44, 9.45], B, True), ("P4, sound and lips", [1.02, 1.53, 1.87, 2.79, 5.34], P, False)], 12)
table(s, 7.6, 2.1, 4.85, [["Test WER (%)", "clean", "-5 dB"], ["B1, sound only", "1.96", "9.45"], ["B2 v2, lips only", "32.20", "32.20"], ["B3 v2, concatenate", "1.16", "5.21"], ["P1, from scratch", "12.58", "16.28"], ["P4, warm start", "1.02", "5.34"], ["P4 + grammar", "0.71", "3.95"]], [2.65, 1.1, 1.1], 15, .4, (5,))
text(s, 7.6, 5.05, 4.85, 1.2, ["Warm start: 12.58 % to 1.02 %", "Sound removed: P4 31.6 %, B3 v2 75.3 %"], 17)
take(s, "P4 ties concatenation on full input, and degrades far better when a stream is lost.")

# 6
s = slide("The 3-D front end matters most in noise; attention adds a small gain", "Speaker: Ainomugisha Faith. One component removed at a time, same budget. X2 at -5 dB: +0.55 [0.26, 0.83] greedy; with grammar 3.96 against 3.95. 95 % paired bootstrap intervals over clips. Sizes: analysis/01_grid/bootstrap.txt.")
bars(s, .8, 1.95, 7.6, 4.25, ["clean", "10 dB", "5 dB", "0 dB", "-5 dB"], [("X1: no modality dropout", [.55, .55, .70, .74, .98], B), ("X2: concatenation", [.20, .25, .45, .40, .55], Y), ("X3: 2-D front end", [.38, .69, .77, 1.13, 2.16], P)], 2.5, "WER added (points)", fmt="0.00", gap=50)
text(s, 8.7, 2.2, 3.75, 4, ["**+2.16 points** at -5 dB without 3-D motion in the lips", "**+0.98** without modality dropout", "**+0.55** [0.26, 0.83] without attention and gate; with grammar decoding the gap closes (3.96 against 3.95 %)"], 18, gap=12)
take(s, "Every component earns its place. The last one only just.")

# 7
s = slide("GRID did not transfer: 109 % WER on films, so we ran seven training campaigns", "Speaker: Cole Rodney Migisha. Clean film test, greedy; 43 clips against subtitles up to v4, 41 re-cut clips with Whisper labels from v5. 109 % means more errors than reference words. v3 was stopped by us after two trials.")
table(s, .92, 1.95, 11.5, [["Run", "Training data", "What changed", "Film WER", "What it taught us"], ["v0", "GRID; then films and GRID", "P4 as is; fine-tuned", "109.2; 102.0", "51 words is a game, not a language"], ["v1", "193 film clips", "26-setting sweep, 3 seeds", "103.1", "Too little data"], ["v2", "1,156 film clips", "11 ResNet variations", "103.2", "More data, same wall"], ["v3", "41,415 film and TED", "11-trial sweep, stopped", "not scored", "Encoders too small, labels bad"], ["v4", "38,677 relabelled", "WavLM, Auto-AVSR, 4 fusions", "29.7", "Freeze, gate, warm start"], ["v5", "37,634, 0.32 s wider", "Same recipe, beam + LM", "30.1 (27.3)", "Edge words remain (deployed)"], ["v6", "v5 + interference", "Silent, replaced, talk-over", "48.4 (47.3)", "Robust there, worse clean"]], [.7, 2.7, 2.9, 1.6, 3.6], 15, .5, (6,))
take(s, "Same task, bigger wall: the bottleneck moved from words to data to labels to encoders.")

# 8
s = slide("Three discoveries mattered more than any tuning", "Speaker: Cole Rodney Migisha. Labels: lecturer may ask how we knew; zero-shot Auto-AVSR scored 99 % on TED but 89 % on films, which was implausible, so we checked the text with Whisper. Film labels disagreed by only 11.6 %. Crop: 142 TED validation clips. Encoder: film test, clean.")
for i, (h, sub, cats, vals, f) in enumerate([("1. The labels were wrong", "TED subtitle text against what was said (Whisper)", ["TED train", "TED test", "Films (val)"], [95.3, 84.3, 11.6], None), ("2. The crops were wrong", "Zero-shot lip reading on 142 TED clips", ["Our tight crop", "Zoomed out", "Auto-AVSR crop"], [67.9, 58.3, 45.3], None), ("3. The ears were too small", "Film test, clean speech", ["GRID-style v2", "WavLM first", "WavLM tuned"], [103.2, 36.9, 32.1], None)]):
    x = .92 + i * 3.9; text(s, x, 1.95, 3.7, .4, h, 18, NAVY, True); text(s, x, 2.38, 3.7, .6, sub, 13, MUTE)
    bars(s, x - .1, 2.85, 3.8, 3.3, cats, [("WER", vals, [P, Y, B][i])], 118, "WER (%)", gap=70)
take(s, "Check labels with an independent recogniser, and match the pretrained model's crop.")

# 9
s = slide("Fusion took four attempts; freezing the strong stream won", "Speaker: Cole Rodney Migisha. TED test, 1,122 clips, greedy. Fusion 1 (P4-style cross-attention) ignored lips: gate 0.9, shuffling the video changed nothing. Fusion 2 lip-anchored: shuffled video 93.7 %. Fusion 3 gated: gate 0.46 to 0.35. ws_v4 is the warm start. Pre-registered v5 success rule (1 point clean and on average) was not met: +0.74 clean.")
line(s, .8, 1.95, 7.1, 4.25, ["clean", "0", "-5", "-10"], [("audio-only twin", [17.4, 23.4, 31.5, 43.8], B, True), ("fusion 2, lip-anchored", [26.9, 29.9, 33.2, 36.2], Y, False), ("fusion 3, gated", [18.5, 22.8, 27.4, 32.9], G, False), ("ws_v4, warm start", [17.2, 21.9, 26.4, 31.4], P, False)], 50)
text(s, 8.2, 2.1, 4.25, 4, ["**1** P4-style attention ignored the lips", "**2** Lip-anchored used them, but paid 9.5 points on clean speech", "**3** Gated: close, not equal", "**4** Frozen twin + gate at 95 % sound: level with or better than the twin everywhere"], 18, gap=10)
take(s, "v5 kept this recipe, though it missed the success rule we set in advance.")

# 10
s = slide("On unseen talks and films, lips cut the error as noise rises", "Speaker: Lisa Lusinga Namugenyi. Beam + LM chosen on validation only, test scored once. 95 % intervals resample talks (TED) or clips (films). TED -10 dB: -13.8 [-17.0, -10.5]. Clean TED costs 1.3 points [0.6, 1.8]. At 0 dB both intervals include zero. By talk at -10 dB lips helped 55 of 67 and hurt 9; clean they helped 19 and hurt 34.")
text(s, .92, 1.92, 5.5, .4, "TED talks: 67 unseen talks", 16, NAVY, True); text(s, 6.9, 1.92, 5.5, .4, "Films: 41 clips, unseen titles", 16, NAVY, True)
line(s, .8, 2.25, 5.8, 2.9, ["clean", "0", "-5", "-10"], [("sound only", [15.7, 21.5, 29.6, 42.3], B, True), ("sound and lips", [16.9, 20.5, 24.7, 28.5], P, False)], 50)
line(s, 6.8, 2.25, 5.8, 2.9, ["clean", "0", "-5", "-10"], [("sound only", [27.7, 39.8, 53.1, 64.5], B, True), ("sound and lips", [27.3, 34.8, 41.8, 49.2], P, False)], 75)
table(s, .92, 5.2, 11.5, [["Gain in points", "clean", "0 dB", "-5 dB", "-10 dB"], ["TED", "+1.3 [0.6, 1.8]", "-1.0 [-2.4, 0.3]", "-4.9 [-7.0, -2.9]", "-13.8 [-17.0, -10.5]"], ["Films", "-0.4 [-5.5, 5.3]", "-5.1 [-10.7, 0.9]", "-11.3 [-17.9, -5.2]", "-15.2 [-24.8, -5.6]"]], [2.3, 2.3, 2.3, 2.3, 2.3], 14, .34)
take(s, "The lips pay off from -5 dB down, and cost 1.3 points on clean TED.")

# 11
s = slide("Explainability: the gate moves to the lips, and shuffled lips break the model", "Speaker: Lisa Lusinga Namugenyi. Gate: 3,998 clips per SNR, Spearman 0.47. Shuffled video is the causal test: fusion 3 on TED at -10 dB goes 35.7 to 70.6 %. Grad-CAM was not produced. The gate is not a calibrated confidence: lower on wrong captions (0.646) than right ones (0.707), but overlapping.")
s.shapes.add_picture(str(F / "slots_and_gate.png"), I(.92), I(1.98), width=I(8.2)).name = "Slot errors and gate"
s.shapes.add_picture(str(R / "reports/gate_analysis/attention_heatmap.png"), I(.92), I(4.6), height=I(1.65)).name = "Attention heatmap"
text(s, 4.75, 4.62, 4.5, 1.6, ["**Attention** (left): near-diagonal where words are spoken", "**Shuffled lips:** 35.7 to 70.6 % WER at -10 dB on TED (fusion 3)"], 16)
text(s, 9.35, 2.0, 3.1, 4.2, ["**Gate** falls at every step: 0.804 clean to 0.691 at -5 dB", "**Letters** are the hard slot: 26.1 % for sound, 12.3 % with lips", "**n read as m** 78 times by sound, 7 with lips", "**p read as b** 35 times: they look alike on the lips"], 16, gap=10)
take(s, "The model looks where it should, but the gate is not a confidence score.")

# 12
s = slide("Where it fails: the wrong voice, short clips and unseen conditions", "Speaker: Wakisa Isabelle. TED, beam + LM. Silent: 100 % for sound only by definition; ws_v5 44.7. Replaced voice: ws_v5 103.3 %, lips alone 42.3 %. v6 fixes that but costs 15.9 points on clean. Not tested: blur, low light, occlusion, compression, Ugandan accents.")
bars(s, .8, 1.95, 6.9, 4.25, ["clean", "silent", "talk-over", "replaced"], [("sound only", [15.7, 100, 78.9, 116.6], B), ("ws_v5, deployed", [16.9, 44.7, 57.7, 103.3], P), ("ws_v6, not deployed", [32.8, 42.2, 39.0, 42.3], Y)], 140, "TED WER (%)", fmt="0", gap=50)
text(s, 8.0, 2.0, 4.45, 4.2, ["**Lips rescue (-10 dB):** “if you think you understand quantum theory you dont”, where sound alone wrote “fix as climate country very”", "**Wrong voice:** writes the other person's words (103 %; lips alone 42 %)", "**Short clips** (1 to 5 words) fail at 29 %; over ten words, 15 %", "**Not tested:** blur, low light, occlusion, compression, Ugandan English"], 16, gap=9)
take(s, "v6 cures the wrong voice but costs 15.9 points on clean speech.")

# 13
s = slide("The system: a web page, a checked backend and four models", "Speaker: Wakisa Isabelle, then the live demo. Open lipscribe.pages.dev and enter the access code (never show it on screen). Health check 29 Nov: page and backend up, four models loaded. Captioning was not re-run for this deck, so test it on the presentation machine and have the backup video ready.")
labs = ["Browser\nCloudflare page", "FastAPI\ninput checks", "Decode: 16 kHz\n+ 25 fps", "VAD: up to\n4 s segments", "Face and\nmouth crops", "Model pair\nCTC + LM"]
bx = [box(s, .92 + i * 1.95, 2.0, 1.7, .85, t, 13) for i, t in enumerate(labs)]
for a, b in zip(bx, bx[1:]): arrow(s, a, b)
s.shapes.add_picture(str(F / "app_page.png"), I(.92), I(3.05), height=I(3.15)).name = "Application page"
text(s, 6.2, 3.05, 6.25, 3.2, ["**Live**, **Clip** and **Upload**, for GRID sentences or any speech", "Two captions side by side, with sound and lips trust over time", "**First live words:** about 3 s. **3 s clip:** 2 to 3 s", "**10-minute film:** captioned in 54 s (RTX 4080 SUPER)", "Named errors: no face, no audio, too short, busy, bad file", "No face? The caption falls back to sound only", "**Local launch:** install both requirements files, add the checkpoints, run backend/run_local.sh, open /health"], 16, gap=5)
take(s, "Demo: lipscribe.pages.dev, access code from the team")

# 14
s = slide("Testing, reproducibility and cost", "Speaker: Ansasire Nehum Naamaye. 290 passed, 1 skipped, Python 3.13, 29 Nov 2026; CI uses 3.11. CPU times: Ryzen 7 5800U, network forward pass for a 3 s clip, random weights, 30 runs; face detection and decoding excluded; ws_v5 not timed. Blank lines in results.csv and an encoding fault were found and fixed while rebuilding.")
for i, (n, t) in enumerate([("290", "tests pass, 1 skipped"), ("64 / 64", "batched backend captions match the evaluation (37 of 40 singly)"), ("SHA-256", "pins the frozen checkpoints")]):
    x = .92 + i * 3.9; box(s, x, 2.0, 3.6, 1.45, "", fill=PALE, line=PALE); text(s, x + .1, 2.02, 3.4, .6, n, 30, NAVY, True, PP_ALIGN.CENTER); text(s, x + .15, 2.65, 3.3, .8, t, 15, align=PP_ALIGN.CENTER)
table(s, .92, 3.75, 6.4, [["CPU, 3 s clip", "Params (M)", "MB", "Median (ms)"], ["B1", "3.55", "14.2", "16"], ["B2 v2", "15.00", "60.0", "487"], ["B3 v2", "17.89", "71.6", "515"], ["P4", "18.42", "73.7", "547"]], [2.2, 1.4, 1.2, 1.6], 15, .42)
text(s, 7.6, 3.75, 4.85, 2.4, ["P4's network needs **0.18** of real time on a laptop CPU; the lips encoder is almost all of it", "Core dependencies pinned, CI on every pull request", "GRID bootstrap reproduced exactly; two rebuild faults fixed", "**Not timed:** ws_v5 on CPU, GPU memory"], 16, gap=8)
take(s, "The numbers can be re-run from the repository; the weights live on the GPU machine.")

# 15
s = slide("Conclusion and recommendations", "Speaker: Charis Opol, then all members for questions. Answer the opening question: yes, when the face is visible and the voice belongs to it. Every member should be able to open and explain their component in the contribution matrix of the report.")
text(s, .92, 1.95, 5.6, .4, "What we showed", 20, NAVY, True)
text(s, .92, 2.45, 5.6, 3.8, ["**GRID:** 1.02 % clean, 5.34 % at -5 dB, unseen speakers", "**Real speech:** 13.8 points better at -10 dB on 67 unseen talks", "**Lessons:** check labels, match crops, start fusion from the strong stream", "**Limits:** Whisper references, one seed, 41 film clips, wrong voices, one shared GPU", "**Privacy and ethics:** faces and voices are personal data; access code, temporary files only, no retention policy yet; an aid, never evidence"], 16, gap=8)
text(s, 6.9, 1.95, 5.6, .4, "What we recommend next", 20, NAVY, True)
text(s, 6.9, 2.45, 5.6, 3.8, ["Record consented **Ugandan-English** test clips", "Sweep **blur, low light, occlusion, compression**", "Replace **TED** with data licensed for training", "Detect voice and face mismatch, as v6 shows it pays", "Train three seeds and calibrate confidence"], 18, gap=10)
take(s, "Yes: when the face is visible and the voice belongs to it.")

p.core_properties.title = "LipScribe: final presentation"; p.core_properties.author = "CVDL Group 4"
p.save(str(Path(__file__).parent / "LipScribe_Final_Presentation.pptx"))
