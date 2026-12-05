"""Local blind-review views. The output contains only submitted listing fields."""
import csv
from html import escape
from pathlib import Path
from textwrap import wrap

from PIL import Image, ImageDraw, ImageFont, ImageOps

HTML = """<!doctype html>
<html lang="fr"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Relecture des fiches ABO</title>
<style>
*{box-sizing:border-box} body{margin:0 auto;max-width:1260px;padding:24px;background:#f6f7fa;color:#15233a;font:16px/1.5 system-ui,sans-serif}
header{margin-bottom:20px;max-width:870px} h1{font-size:2rem;margin:0 0 8px} p{margin:8px 0}
.tools{position:sticky;top:0;z-index:1;display:flex;flex-wrap:wrap;align-items:center;gap:14px;padding:14px 0;background:#f6f7fa}
button,select{font:inherit;border:1px solid #6c7d90;border-radius:6px;padding:7px 12px}
button{background:#0b4a81;color:white;cursor:pointer} button:focus-visible,select:focus-visible,input:focus-visible{outline:3px solid #238bf0;outline-offset:3px}
main{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,340px),1fr));gap:16px}
article{border:1px solid #c6d1de;border-radius:8px;background:white;padding:14px;min-width:0}
article img{width:100%;height:210px;object-fit:contain;background:#fff}
article h2{font-size:1.04rem} article span.id{font-family:monospace;font-size:.95rem;color:#364f69}
dl{display:grid;grid-template-columns:auto 1fr;gap:3px 12px;font-size:.92rem} dt{font-weight:600} dd{margin:0;overflow-wrap:anywhere}
label{display:block;margin:10px 0} input,select{display:block;width:100%;font:inherit}
input{padding:7px 10px;border:1px solid #6c7d90;border-radius:6px}
</style></head>
<body><header><h1>Relecture des fiches ABO</h1>
<p>Pour chaque fiche, comparez le produit principal de la photo au titre et aux attributs. Les accessoires, le fond et les ombres peuvent changer son apparence.</p>
<p><strong>Cohérente</strong> si les éléments vérifiables concordent. <strong>Incohérente</strong> si vous voyez une contradiction claire. <strong>Indéterminée</strong> si le produit, sa variante ou la description sont trop ambigus pour trancher. Une caractéristique invisible ne suffit pas à signaler une anomalie.</p>
<p>Indiquez en quelques mots le détail observé pour les fiches incohérentes ou indéterminées. Téléchargez le CSV à la fin ou pour sauvegarder une relecture partielle.</p></header>
<div class="tools"><button id="export" type="button">Télécharger les verdicts CSV</button><span id="progress" aria-live="polite"></span></div>
<main>__CARDS__</main>
<script>
const cards = Array.from(document.querySelectorAll('article'));
const progress = document.getElementById('progress');
const storageKey = '__KEY__';
function update() {
  const count = cards.filter(card => card.querySelector('select').value).length;
  progress.textContent = count + ' fiches renseignées sur ' + cards.length;
}
function records() {
  return cards.map(card => [card.dataset.id, card.querySelector('select').value, card.querySelector('input').value]);
}
try {
  const saved = new Map(JSON.parse(localStorage.getItem(storageKey) || '[]').map(([id, verdict, note]) => [id, [verdict, note]]));
  for (const card of cards) {
    if (!saved.has(card.dataset.id)) continue;
    const [verdict, note] = saved.get(card.dataset.id);
    card.querySelector('select').value = verdict;
    card.querySelector('input').value = note;
  }
} catch {}
document.querySelector('main').addEventListener('input', () => {
  update();
  try { localStorage.setItem(storageKey, JSON.stringify(records())); } catch {}
});
const cell = value => '"' + String(value).replaceAll('"', '""') + '"';
document.getElementById('export').addEventListener('click', () => {
  const rows = [['id', 'verdict', 'note'], ...records().map(([id, verdict, note]) => [id, verdict, /^[=+@-]/.test(note.trim()) ? "'" + note : note])];
  const csv = '\\ufeff' + rows.map(row => row.map(cell).join(',')).join('\\r\\n') + '\\r\\n';
  const url = URL.createObjectURL(new Blob([csv], {type:'text/csv;charset=utf-8'}));
  const link = document.createElement('a');
  link.href = url;
  link.download = 'abo-pilot-review.csv';
  link.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
});
update();
</script></body></html>
"""

ATTRIBUTES = {
    "product_type": "Type", "brand": "Marque", "color": "Couleur", "material": "Matière",
}


def card(row, index):
    attrs = "".join(
        f"<dt>{label}</dt><dd>{escape(row['attributes'][key])}</dd>"
        for key, label in ATTRIBUTES.items() if key in row["attributes"]
    )
    item = row["id"]
    return f"""
<article data-id="{item}">
<span class="id">Fiche {index:02d} · {item}</span>
<img loading="lazy" src="photos/{item}.jpg" alt="Photo du produit">
<h2>{escape(row['title'])}</h2><dl>{attrs}</dl>
<label>Verdict<select><option value="">Choisir</option><option value="consistent">Cohérente</option><option value="inconsistent">Incohérente</option><option value="indeterminate">Indéterminée</option></select></label>
<label>Observation<input type="text" maxlength="240" autocomplete="off"></label>
</article>
"""


def sheets(directory, rows):
    output = directory / "sheets"
    output.mkdir(exist_ok=True)
    width, height, per_sheet = 355, 315, 10
    regular = ImageFont.load_default(size=15)
    photo_height = 185
    for start in range(0, len(rows), per_sheet):
        group = rows[start:start + per_sheet]
        sheet = Image.new("RGB", (width * 2, height * ((len(group) + 1) // 2)), "white")
        draw = ImageDraw.Draw(sheet)
        for pos, row in enumerate(group):
            x = pos % 2 * width
            y = pos // 2 * height
            draw.rectangle((x, y, x + width - 1, y + height - 1), outline="#d1dce8", width=2)
            with Image.open(directory / "photos" / f"{row['id']}.jpg") as source:
                image = ImageOps.contain(ImageOps.exif_transpose(source).convert("RGB"), (width - 18, photo_height))
            sheet.paste(image, (x + (width - image.width) // 2, y + 8))
            draw.text((x + 8, y + 200), f"#{start + pos + 1:02d}  {row['id']}", fill="#1c2d47", font=regular)
            raw = row["attributes"]
            title = wrap(row["title"], width=47)
            if len(title) > 4:
                title = title[:4]
                title[-1] += "…"
            draw.multiline_text((x + 8, y + 222), "\n".join(title), fill="black", font=regular, spacing=2)
            detail = f"Color: {raw['color']} · Type: {raw['product_type']}"
            draw.text((x + 8, y + 294), detail, fill="#212f46", font=regular)
        sheet.save(output / f"pilot-{start // per_sheet + 1:02d}.png")


def make_review(directory: Path, rows):
    used = "-".join((rows[0]["id"], rows[-1]["id"], str(len(rows))))
    html = HTML.replace("__CARDS__", "".join(card(row, index) for index, row in enumerate(rows, 1)))
    (directory / "index.html").write_text(html.replace("__KEY__", f"abo-pilot-{used}"), encoding="utf-8")
    with (directory / "review-template.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("id", "verdict", "note"))
        writer.writerows((row["id"], "", "") for row in rows)
    sheets(directory, rows)
