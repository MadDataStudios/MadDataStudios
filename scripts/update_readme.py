"""Refresh the two auto-generated README sections.

1. Latest videos  - read from the channel's public YouTube RSS feed (no API key).
2. Scorecard      - computed from predictions/ledger.csv.

Usage:  python scripts/update_readme.py            (uses env YT_CHANNEL_ID)
        python scripts/update_readme.py --offline  (scorecard only)
"""
import csv, math, os, re, sys, urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
README = ROOT / "README.md"
LEDGER = ROOT / "predictions" / "ledger.csv"
NS = {"a": "http://www.w3.org/2005/Atom", "yt": "http://www.youtube.com/xml/schemas/2015"}


def replace_block(text, name, body):
    pat = re.compile(rf"(<!-- {name}:START -->)(.*?)(<!-- {name}:END -->)", re.S)
    return pat.sub(lambda m: f"{m.group(1)}\n{body}\n{m.group(3)}", text)


def videos_block(channel_id, n=6):
    url = f"https://www.youtube.com/feeds/videos.xml?channel_id={channel_id}"
    with urllib.request.urlopen(url, timeout=20) as r:
        root = ET.fromstring(r.read())
    cells = []
    for e in root.findall("a:entry", NS)[:n]:
        vid = e.find("yt:videoId", NS).text
        title = e.find("a:title", NS).text.replace("|", "-")
        date = e.find("a:published", NS).text[:10]
        cells.append(f'<a href="https://youtu.be/{vid}"><img src="https://i.ytimg.com/vi/{vid}/mqdefault.jpg" width="260" alt="{title}"></a><br><sub><b>{title}</b><br>{date}</sub>')
    if not cells:
        return "_First video coming January 2027._"
    rows = ["<table>"]
    for i in range(0, len(cells), 3):
        rows.append("<tr>" + "".join(f'<td align="center" valign="top">{c}</td>' for c in cells[i:i+3]) + "</tr>")
    rows.append("</table>")
    return "\n".join(rows)


def scorecard_block():
    allrows = [r for r in csv.DictReader(LEDGER.open())]
    rows = [r for r in allrows if r["type"] == "live" and r["outcome"].strip() in ("0", "1")]
    pending = sum(r["type"] == "live" and not r["outcome"].strip() for r in allrows)
    if not rows:
        return (f"_No live forecasts resolved yet ({pending} pending). "
                "Backtest results are in each video's folder._")
    p = [min(max(float(r["prob"]), 1e-6), 1 - 1e-6) for r in rows]
    y = [int(r["outcome"]) for r in rows]
    n = len(rows)
    brier = sum((pi - yi) ** 2 for pi, yi in zip(p, y)) / n
    avg_p, hit = sum(p) / n, sum(y) / n
    return ("| Live forecasts resolved | Pending | Average probability given | Share that happened | Brier score |\n"
            "|---|---|---|---|---|\n"
            f"| {n} | {pending} | {avg_p:.0%} | {hit:.0%} | {brier:.3f} |\n\n"
            "<sub>Well calibrated = the two middle columns match over time. Brier: 0 is perfect.</sub>")


def main():
    text = README.read_text()
    text = replace_block(text, "SCORECARD", scorecard_block())
    cid = os.environ.get("YT_CHANNEL_ID", "").strip()
    if "--offline" not in sys.argv and cid:
        text = replace_block(text, "VIDEOS", videos_block(cid))
    README.write_text(text)


if __name__ == "__main__":
    main()
