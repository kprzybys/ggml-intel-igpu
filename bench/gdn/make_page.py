"""Synthetic A4 page (150 dpi) for OCR timing: heading, paragraphs, table. Text written for this test (no real documents)."""
from PIL import Image, ImageDraw, ImageFont
import sys, textwrap
W, H = 1240, 1754
im = Image.new("RGB", (W, H), "white"); d = ImageDraw.Draw(im)
F = "/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf"; FB = "/usr/share/fonts/truetype/dejavu/DejaVuSerif-Bold.ttf"
f, fb, fh = ImageFont.truetype(F, 22), ImageFont.truetype(FB, 22), ImageFont.truetype(FB, 34)
y = 110
d.text((110, y), "Sprawozdanie z próbnego pomiaru wydajności", font=fh, fill="black"); y += 70
paras = [
 "Niniejszy dokument został wygenerowany automatycznie wyłącznie na potrzeby testu rozpoznawania tekstu. Zawiera zdania "
 "z polskimi znakami diakrytycznymi: zażółć gęślą jaźń, źdźbło, żółwik, łódź, ćma, śnieg, ńa — oraz liczby 1234,56 i daty 2026-11-22.",
 "W pierwszym etapie zmierzono czas przetwarzania strony przez dwa modele. Każdy pomiar powtórzono trzykrotnie, a do tabeli "
 "wpisano wartość środkową. Temperatura otoczenia wynosiła 21 °C, a zasilanie pochodziło z sieci.",
 "The second paragraph is written in English to check mixed-language pages. It mentions a few technical terms such as "
 "recurrent state, linear attention, register file and shared local memory, which should be transcribed verbatim.",
 "Wnioski: model o mniejszej liczbie parametrów nie musi być szybszy, jeżeli jego warstwy nie są obsługiwane przez "
 "akcelerator. Dalsze prace obejmą porównanie jakości na dokumentach z tabelami, pieczęciami i odręcznymi dopiskami.",
]
for p in paras:
    for line in textwrap.wrap(p, 82):
        d.text((110, y), line, font=f, fill="black"); y += 34
    y += 22
y += 10
rows = [("Lp.", "Pozycja", "Ilość", "Cena [zł]"), ("1", "Papier A4, ryza 500 ark.", "12", "23,90"),
        ("2", "Toner do drukarki laserowej", "3", "189,00"), ("3", "Segregator z mechanizmem", "40", "7,45"),
        ("4", "Długopis żelowy, niebieski", "150", "2,10"), ("5", "Zszywacz biurowy", "6", "34,99")]
xs = [110, 190, 760, 900, 1130]
for i, r in enumerate(rows):
    for j, c in enumerate(r):
        d.text((xs[j] + 10, y + 8), c, font=fb if i == 0 else f, fill="black")
    d.line((xs[0], y, xs[-1], y), fill="black", width=2); y += 44
d.line((xs[0], y, xs[-1], y), fill="black", width=2)
for x in xs: d.line((x, y - 44 * len(rows), x, y), fill="black", width=2)
y += 60
for line in textwrap.wrap("Razem do zapłaty: 1 316,61 zł (słownie: jeden tysiąc trzysta szesnaście złotych 61/100). "
                          "Dokument nie wymaga podpisu.", 82):
    d.text((110, y), line, font=f, fill="black"); y += 34
im.save(sys.argv[1]); print(sys.argv[1], im.size)
