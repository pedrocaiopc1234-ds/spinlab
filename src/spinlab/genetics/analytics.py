"""Exportação simples de resultados e gráficos SVG sem dependências extras."""
import csv
import json
from pathlib import Path


def update_charts(directory):
    directory = Path(directory)
    reports = [json.loads(p.read_text(encoding="utf-8"))
               for p in sorted(directory.glob("generation_*.json"))]
    if not reports:
        return
    with (directory/"summary.csv").open("w",newline="",encoding="utf-8") as f:
        writer = csv.DictWriter(f,fieldnames=["generation","best","mean","median","std","diversity","parameters"])
        writer.writeheader()
        for r in reports:
            writer.writerow({k:r[k] for k in ("generation","best","mean","median","std","diversity")}
                | {"parameters":sum(i["parameters"] for i in r["individuals"])//len(r["individuals"])})
    for name, series in {
        "fitness":{"Melhor":[r["best"] for r in reports],"Média":[r["mean"] for r in reports]},
        "diversity":{"Diversidade":[r["diversity"] for r in reports]},
        "parameters":{"Parâmetros médios":[sum(i["parameters"] for i in r["individuals"])/len(r["individuals"]) for r in reports]},
    }.items():
        values = [v for line in series.values() for v in line]
        low, high = min(values), max(values)
        span = high-low or 1
        lines = ['<svg xmlns="http://www.w3.org/2000/svg" width="640" height="320" viewBox="0 0 640 320">',
                 '<rect width="640" height="320" fill="white"/>',
                 '<path d="M65 30 V260 H610" stroke="#777" fill="none"/>',
                 f'<text x="8" y="40" font-size="12">{high:.2f}</text>',
                 f'<text x="8" y="260" font-size="12">{low:.2f}</text>',
                 '<text x="280" y="300" font-size="14">Geração</text>']
        for n,(label,line) in enumerate(series.items()):
            color = ("#1464a0","#d36a19")[n%2]
            points = " ".join(f"{65+540*j/max(1,len(line)-1):.1f},{260-220*(v-low)/span:.1f}" for j,v in enumerate(line))
            lines.append(f'<polyline points="{points}" fill="none" stroke="{color}" stroke-width="3"/>')
            lines.append(f'<text x="{80+n*180}" y="20" fill="{color}" font-size="13">{label}</text>')
        lines.append("</svg>")
        (directory/f"{name}.svg").write_text("".join(lines),encoding="utf-8")
