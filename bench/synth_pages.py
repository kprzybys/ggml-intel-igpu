#!/usr/bin/env python3
"""Synthetic Polish test pages for OCR benchmarks (no real documents): 24 A4 pages rendered at 150 DPI, in four kinds
(6 each): prose, tables (invoice / list style), two columns with headings, and "scans" (prose rendered at 80 DPI,
greyed, re-embedded and rendered again at 150 DPI). Text is drawn from fixed word lists with a fixed seed, so every run
gives the same pages. Writes page_NN.png and page_NN.txt (the text that was set) into the output directory.

  synth_pages.py OUT_DIR            (needs pymupdf)
"""
import random, sys
from pathlib import Path
import pymupdf

SUBJ = ["Wynajmujący", "Najemca", "Zarząd wspólnoty", "Sprzedawca", "Kupujący", "Szkoła", "Urząd gminy", "Spółdzielnia",
        "Właściciel lokalu", "Wykonawca", "Zamawiający", "Komisja rewizyjna", "Dyrektor", "Pełnomocnik"]
VERB = ["zobowiązuje się do", "oświadcza gotowość do", "przyjmuje do wiadomości konieczność", "zapewnia możliwość",
        "wyraża zgodę na", "odpowiada za", "przekazuje dokumenty dotyczące", "potwierdza termin"]
OBJ = ["terminowego regulowania czynszu", "przeglądu instalacji gazowej", "wymiany okien w klatce schodowej",
       "rozliczenia zużycia wody", "remontu dachu budynku", "dostawy materiałów biurowych", "naprawy ogrodzenia",
       "organizacji zebrania rocznego", "przedłużenia umowy najmu", "odbioru końcowego robót", "zmiany taryfy opłat",
       "ubezpieczenia nieruchomości", "rozbudowy parkingu", "modernizacji oświetlenia"]
TAIL = ["w terminie czternastu dni", "zgodnie z regulaminem", "na zasadach określonych w załączniku",
        "po uzyskaniu zgody zarządu", "do końca bieżącego kwartału", "w wysokości ustalonej uchwałą",
        "bez dodatkowych opłat", "z zachowaniem formy pisemnej"]
ITEMS = ["Czynsz podstawowy", "Fundusz remontowy", "Woda zimna", "Ciepła woda", "Wywóz odpadów", "Energia wspólna",
         "Konserwacja windy", "Ubezpieczenie", "Sprzątanie klatki", "Opłata za garaż", "Domofon", "Ogrzewanie"]
HEADS = ["Postanowienia ogólne", "Obowiązki stron", "Terminy i płatności", "Odpowiedzialność", "Rozwiązanie umowy",
         "Postanowienia końcowe", "Uwagi komisji", "Plan prac na rok"]
FONT_SIZES = [9, 10, 11, 12]
# TrueType fonts with Polish letters (the PDF base-14 fonts have none); first existing pair wins
FONTS = [("/usr/share/fonts/truetype/liberation/LiberationSerif-Regular.ttf",
          "/usr/share/fonts/truetype/liberation/LiberationSerif-Bold.ttf"),
         ("/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSerif-Bold.ttf")]
REG, BOLD = next((r, b) for r, b in FONTS if Path(r).exists() and Path(b).exists())


def fonts(page):
    page.insert_font(fontname="reg", fontfile=REG)
    page.insert_font(fontname="bold", fontfile=BOLD)


def sentence(rng):
    return f"{rng.choice(SUBJ)} {rng.choice(VERB)} {rng.choice(OBJ)} {rng.choice(TAIL)}."


def para(rng, n):
    return " ".join(sentence(rng) for _ in range(n))


def prose(page, rng):
    title = f"Protokół nr {rng.randint(1, 99)}/{rng.randint(2019, 2026)}"
    fs = rng.choice(FONT_SIZES)
    text = title + "\n\n" + "\n\n".join(para(rng, rng.randint(3, 6)) for _ in range(rng.randint(5, 8)))
    page.insert_textbox(pymupdf.Rect(60, 60, 535, 790), text, fontsize=fs, fontname="reg")
    return text


def table(page, rng):
    title = f"Rozliczenie opłat za okres {rng.randint(1, 12):02d}/{rng.randint(2020, 2026)}"
    rows = rng.sample(ITEMS, rng.randint(7, 12))
    lines = [title, "", "Lp.  Pozycja                    Ilość    Cena    Wartość"]
    y = 120
    page.insert_text((60, 80), title, fontsize=14, fontname="bold")
    page.insert_text((60, y), "Lp.", fontsize=11, fontname="bold")
    for x, h in ((100, "Pozycja"), (300, "Ilość"), (370, "Cena"), (450, "Wartość")):
        page.insert_text((x, y), h, fontsize=11, fontname="bold")
    page.draw_line((55, y + 5), (540, y + 5))
    total = 0
    for i, it in enumerate(rows, 1):
        q, c = rng.randint(1, 40), rng.randint(100, 9999) / 100
        v = round(q * c, 2); total += v
        y += 22
        cells = (str(i), it, str(q), f"{c:.2f}".replace(".", ","), f"{v:.2f}".replace(".", ","))
        for x, s in zip((60, 100, 300, 370, 450), cells):
            page.insert_text((x, y), s, fontsize=11, fontname="reg")
        page.draw_line((55, y + 6), (540, y + 6), width=0.3)
        lines.append("  ".join(cells))
    y += 30
    tot = f"Razem do zapłaty: {total:.2f} zł".replace(".", ",")
    page.insert_text((300, y), tot, fontsize=12, fontname="bold")
    note = para(rng, 3)
    page.insert_textbox(pymupdf.Rect(60, y + 30, 535, 790), note, fontsize=10, fontname="reg")
    return "\n".join(lines + [tot, note])


def columns(page, rng):
    out = []
    for x0 in (50, 310):
        y = 60
        parts = []
        for _ in range(3):
            h = rng.choice(HEADS); p = para(rng, rng.randint(2, 4))
            parts.append(h + "\n" + p)
        text = "\n\n".join(parts)
        page.insert_textbox(pymupdf.Rect(x0, y, x0 + 240, 790), text, fontsize=10, fontname="reg")
        out.append(text)
    return "\n\n".join(out)


def make(out: Path):
    out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(20261120)
    kinds = ["prose", "table", "columns", "scan"] * 6
    for n, kind in enumerate(kinds, 1):
        doc = pymupdf.open()
        page = doc.new_page(width=595, height=842)
        if kind == "scan":
            src = pymupdf.open(); sp = src.new_page(width=595, height=842); fonts(sp)
            text = prose(sp, rng)
            pix = sp.get_pixmap(dpi=80, colorspace=pymupdf.csGRAY)
            page.insert_image(page.rect, stream=pix.tobytes("png"))
        else:
            fonts(page)
            text = {"prose": prose, "table": table, "columns": columns}[kind](page, rng)
        (out / f"page_{n:02d}.png").write_bytes(page.get_pixmap(dpi=150).tobytes("png"))
        (out / f"page_{n:02d}.txt").write_text(text + "\n")
    print(f"{len(kinds)} pages in {out}")


if __name__ == "__main__":
    make(Path(sys.argv[1]))
