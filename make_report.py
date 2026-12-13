"""Build reports/report.docx from reports/metrics.json and the scorer chart.

Run after `python train.py` and `python score.py ...`.
"""
from __future__ import annotations

import json
from pathlib import Path

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

REPORTS = Path("reports")
SCORER_CHART = Path("scorer_results/candidate_december.png")
TEAL = RGBColor(0x06, 0x4A, 0x56)
GREY = RGBColor(0x55, 0x66, 0x6B)

NO, FULL, FINAL = "XGBoost, no trend", "XGBoost, full linear trend", "XGBoost, damped trend (final)"
BASE = "Naive rate-per-mile baseline"


def setup(doc: Document):
    sec = doc.sections[0]
    sec.left_margin = sec.right_margin = Inches(0.95)
    sec.top_margin = sec.bottom_margin = Inches(0.8)
    normal = doc.styles["Normal"]
    normal.font.name = "Calibri"
    normal.font.size = Pt(10.5)
    normal.paragraph_format.space_after = Pt(6)
    normal.paragraph_format.line_spacing = 1.12
    for name, size in (("Heading 1", 13), ("Title", 20)):
        st = doc.styles[name]
        st.font.name = "Calibri"
        st.font.size = Pt(size)
        st.font.bold = True
        st.font.color.rgb = TEAL
    doc.styles["Heading 1"].paragraph_format.space_before = Pt(12)
    doc.styles["Heading 1"].paragraph_format.space_after = Pt(4)


def para(doc, text, size=None, color=None, after=None):
    p = doc.add_paragraph()
    run = p.add_run(text)
    if size:
        run.font.size = Pt(size)
    if color:
        run.font.color.rgb = color
    if after is not None:
        p.paragraph_format.space_after = Pt(after)
    return p


def bullet(doc, text):
    p = doc.add_paragraph(style="List Bullet")
    p.add_run(text)
    p.paragraph_format.space_after = Pt(3)
    return p


def shade(cell, hex_fill):
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), hex_fill)
    tc_pr.append(shd)


def table(doc, header, rows, widths, bold_col=None, right_from=1):
    t = doc.add_table(rows=1, cols=len(header))
    t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for i, h in enumerate(header):
        c = t.rows[0].cells[i]
        c.text = ""
        r = c.paragraphs[0].add_run(h)
        r.bold = True
        r.font.size = Pt(9.5)
        shade(c, "E6EEF0")
    for row in rows:
        cells = t.add_row().cells
        for i, v in enumerate(row):
            cells[i].text = ""
            r = cells[i].paragraphs[0].add_run(str(v))
            r.font.size = Pt(9.5)
            r.bold = bold_col is not None and i == bold_col
            if i >= right_from:
                cells[i].paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.RIGHT
    for row in t.rows:
        for i, w in enumerate(widths):
            row.cells[i].width = Inches(w)
        for c in row.cells:
            c.paragraphs[0].paragraph_format.space_after = Pt(1)
    doc.add_paragraph().paragraph_format.space_after = Pt(2)
    return t


def main():
    m = json.loads((REPORTS / "metrics.json").read_text())
    e, bt, fm = m["eda"], m["backtest"], m["final_model"]
    folds = bt["folds"]
    main_fold = folds[0]["models"]
    final = main_fold[FINAL]
    with_bad = folds[0]["final_model_on_all_labels_incl_corrupted"]
    uc = bt["unseen_city"]
    mean = lambda k: sum(f["models"][k]["MAPE_pct"] for f in folds) / len(folds)
    shift = fm["validation_pct_above_no_trend_model"]
    dec = m["december"]

    doc = Document()
    setup(doc)
    doc.add_heading("Freight Rate Prediction: Validation Report", level=0)
    para(doc, "Prepared by: [your name]   |   Code and run instructions: [GitHub link]", size=9.5, color=GREY, after=10)

    # ------------------------------------------------------------------ problem
    doc.add_heading("The problem", level=1)
    para(doc,
         f"The labelled data covers January to October 2025 ({e['train_rows']:,} loads). The {e['validation_rows']:,} loads "
         "I had to price are all from November and December 2025, after the last training date. So this is really a "
         "forecasting problem, and that drove most of my decisions, starting with how I split the data.")

    # ------------------------------------------------------------------ split
    doc.add_heading("How I split and validated the data", level=1)
    para(doc,
         "I tested the model the same way it will be used: train on the past, predict the next two months. I used a "
         "date-based split and repeated it three times, moving the cut-off back each time:")
    table(doc, ["Split", "Train on", "Test on", "Test loads"], [
        ["1 (main)", "Jan to Aug", "Sep to Oct", f"{folds[0]['models'][FINAL]['n']:,}"],
        ["2", "Jan to Jun", "Jul to Aug", f"{folds[1]['models'][FINAL]['n']:,}"],
        ["3", "Jan to Apr", "May to Jun", f"{folds[2]['models'][FINAL]['n']:,}"],
    ], widths=[1.0, 1.4, 1.4, 1.1], right_from=3)
    para(doc,
         "Split 1 is the one I lean on most, because it has 8 months of history, close to the 10 months the final "
         "model is trained on. Within each split, everything the model learns (the trend and the trees) comes only "
         "from the training months.")
    para(doc,
         "I deliberately avoided a random K-fold split. Loads picked up on the same day share the same market, so a "
         "random split lets the model learn a test day's market from its neighbours, and it never has to predict "
         f"forward in time. When I ran one anyway it reported {bt['random_kfold']['MAPE_pct']:.2f}% error, better than "
         f"the {final['MAPE_pct']:.2f}% from the date-based test. That gap is the optimism I wanted to keep out of my "
         "numbers.")
    para(doc,
         "Two things are computed on the whole file, and I checked that neither leaks information. The bad-label "
         "filter turns out to be the same as a simple per-row rule on rate per mile, so it uses nothing from other "
         "rows. The daily averages of market_index and quote_signal use only inputs, never prices, and the same "
         "inputs exist for the validation loads.")
    para(doc,
         "My main metric is MAPE (mean absolute percentage error), alongside MAE in dollars. Both are measured on test "
         "loads with clean labels.")

    # ------------------------------------------------------------------ results
    doc.add_heading("Results", level=1)
    rows = []
    for name, f in zip(["1: Sep to Oct", "2: Jul to Aug", "3: May to Jun"], folds):
        mm = f["models"]
        rows.append([name, f"{mm[BASE]['MAPE_pct']:.2f}%", f"{mm[NO]['MAPE_pct']:.2f}%", f"{mm[FULL]['MAPE_pct']:.2f}%",
                     f"{mm[FINAL]['MAPE_pct']:.2f}%  (${mm[FINAL]['MAE']:.0f})"])
    rows.append(["Average", f"{mean(BASE):.2f}%", f"{mean(NO):.2f}%", f"{mean(FULL):.2f}%", f"{mean(FINAL):.2f}%"])
    table(doc, ["Test period", "Baseline", "No trend", "Full trend", "Final model (MAE)"], rows,
          widths=[1.35, 0.95, 0.95, 0.95, 1.6], bold_col=4)
    para(doc,
         f"On the main split, the final model is off by {final['MAPE_pct']:.2f}% on average, or about "
         f"${final['MAE']:.0f} per load. The baseline, a median rate per mile for each equipment type and distance "
         f"band, is off by {main_fold[BASE]['MAPE_pct']:.2f}%. The final model was the best option in all three "
         "periods. July and August were harder for every model, which tells me the error moves around from one "
         "period to the next, so I'd expect something between about 1.5% and 2.7% on November and December.")
    para(doc,
         "Eight cities in the validation file never appear in the training data. To check how much that matters, "
         "I removed 8 cities from training completely and re-ran split 1. Lanes touching those cities came in at "
         f"{uc['lanes_with_unseen_city']['MAPE_pct']:.2f}% against {uc['lanes_with_seen_cities']['MAPE_pct']:.2f}% "
         "for known lanes, so new cities cost a little accuracy but not much.")

    # ------------------------------------------------------------------ data issues
    doc.add_heading("Data issues and how I handled them", level=1)
    bullet(doc,
           f"{e['corrupted_labels']} prices ({e['corrupted_labels'] / e['train_rows'] * 100:.1f}%) were clearly wrong: "
           "2 to 5 times too high or too low for the distance. There was a wide gap between these and normal loads, "
           "so I removed them from training. If the validation set has similar rows, they'll push up any average-based "
           f"score. On split 1, including them raises my error to {with_bad['MAPE_pct']:.1f}%, while the median error "
           f"stays at {with_bad['MedianAPE_pct']:.1f}%.")
    bullet(doc,
           f"{e['negative_weight']['train']} weights were negative. Their prices match positive weights of the same "
           f"size, so I took the absolute value. {e['weight_at_cap_47500']['train']:,} weights sit at exactly 47,500 lb, "
           "which looks like a cap, so I added a flag for it.")
    bullet(doc,
           f"Missing values: weight ({e['missing_weight']['train']} rows) is left for XGBoost to handle natively. "
           f"market_index ({e['missing_market_index']['train']} rows) is filled with that day's average.")
    bullet(doc,
           "For the cities missing from training, I describe each lane with pickup and delivery coordinates instead of "
           "city names, so the model can still place them.")

    # ------------------------------------------------------------------ model
    doc.add_heading("The model", level=1)
    para(doc,
         "I used XGBoost on the log of the price, because prices scale with distance, equipment and the market, and a "
         "log target turns that into percentage error. The inputs are distance, coordinates, equipment, weight, and "
         "market_index and quote_signal. For the market inputs I use both each load's own value and that day's average "
         "across all loads. Each load's value is noisy, but the daily average is a much cleaner read of the market.")
    para(doc,
         f"The one unusual part is the trend. Prices rose about {fm['trend_pct_per_year_estimated']:.1f}% a year more "
         "than the market inputs explain, and a tree model can't carry a trend past the last date it has seen. So I "
         "take the trend out of the target before training and add it back when predicting. In testing, leaving the "
         "trend out made every period too low, and using the full trend made every period too high. Using half of it "
         "was best in all three. I chose that half from these same test periods, so it's the part I'd watch most "
         f"closely. It raises my November and December prices by about {shift['2025-11']:.0f}% compared with no trend. "
         "If prices go flat over the holidays, my predictions will run about 2% high.")

    # ------------------------------------------------------------------ December
    doc.add_heading("December chart", level=1)
    para(doc,
         "Fixed inputs: Lexington to Fort Wayne, 360 miles, Dry Van, 32,000 lb. Only the date changes. The December file "
         "doesn't include market_index or quote_signal, so for each date I used that day's average across the "
         f"validation loads. Predictions range from ${dec['min']:.0f} to ${dec['max']:.0f}, about "
         f"${dec['mean'] / 360:.2f} a mile. Real loads on this lane in September and October were $778 to $865. The "
         "weekly ups and downs come from the market index, which peaks every Thursday and dips on Sundays and Mondays "
         "throughout the year.")
    doc.add_picture(str(SCORER_CHART), width=Inches(6.5))
    doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER

    props = doc.core_properties
    props.title = "Freight Rate Prediction: Validation Report"
    props.author = ""
    props.comments = ""
    props.last_modified_by = ""

    out = REPORTS / "report.docx"
    doc.save(out)
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
