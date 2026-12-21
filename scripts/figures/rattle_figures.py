"""anthropics/rattle 노트의 그림을 생성한다.

    python scripts/figures/rattle_figures.py              readings/repos/assets/rattle_*.svg 를 다시 쓴다
    python scripts/figures/rattle_figures.py --inline DIR  HTML 보고서용 (접두어, 생성 메모 없이 DIR/<이름>.svg)

SVG 는 손으로 고치지 않는다. 수치는 레포 rattle/examples/zlib/benchmark/README.md 「Results (preliminary)」
표 (커밋 3237c14) 의 rattle-faster 열(각 칸 두 번째 값)을 그대로 옮겼다.
"""
import sys
from pathlib import Path

FONT = "-apple-system,'Apple SD Gothic Neo','Noto Sans KR',sans-serif"
INK, SUB, GRID = "#1f2328", "#59636e", "#d8dee4"
GRAY, BLUE, ORANGE, RED = "#8b949e", "#2563eb", "#ea580c", "#dc2626"
SHOW_NOTE = True
NOTE = "생성: python scripts/figures/rattle_figures.py, 손으로 고치지 말 것"
ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "readings" / "repos" / "assets"

# (데이터셋, 레벨 6 압축 / libdeflate, 해제 / libdeflate)  rattle-faster, AMD EPYC 9R45
FASTER_VS_LIBDEFLATE = [
    ("held-out", 1.69, 1.51),
    ("held-out fresh", 1.55, 1.28),
    ("Silesia", 1.80, 1.59),
    ("Canterbury", 1.27, 1.60),
    ("Canterbury fresh", 0.80, 0.91),
    ("32 KiB", 1.23, 1.42),
    ("32 KiB fresh", 0.62, 0.76),
    ("4 KiB", 0.90, 1.01),
    ("4 KiB fresh", 0.21, 0.35),
]


def svg(w, h, body, title):
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" '
            f'role="img" aria-label="{title}" style="max-width:100%;height:auto;font-family:{FONT}">'
            f'<title>{title}</title><rect width="{w}" height="{h}" fill="#ffffff"/>{body}'
            + (f'<text x="{w-8}" y="{h-6}" font-size="9" fill="{GRAY}" text-anchor="end">{NOTE}</text>' if SHOW_NOTE else "")
            + '</svg>')


def t(x, y, s, size=12, fill=INK, anchor="start", weight="normal"):
    return (f'<text x="{x}" y="{y}" font-size="{size}" fill="{fill}" text-anchor="{anchor}" '
            f'font-weight="{weight}">{s}</text>')


def fig_zlib_multiples():
    w, L, R, T = 720, 150, 680, 92
    row, n = 40, len(FASTER_VS_LIBDEFLATE)
    B = T + row * n
    h = B + 78
    vmax = 2.0
    X = lambda v: L + (R - L) * v / vmax
    out = t(20, 28, "rattle-faster 의 libdeflate 대비 속도 배수 (데이터셋별)", 15, INK, weight="bold")
    out += t(20, 48, "1.0 오른쪽이면 libdeflate 보다 빠르다. fresh 는 프로세스마다 파일 하나, 출력 페이지를 처음 건드리는 비용 포함", 11.5, SUB)
    out += f'<rect x="{L}" y="{T - 30}" width="12" height="10" fill="{BLUE}"/>' + t(L + 18, T - 21, "레벨 6 압축", 11.5)
    out += f'<rect x="{L + 110}" y="{T - 30}" width="12" height="10" fill="{ORANGE}"/>' + t(L + 128, T - 21, "해제", 11.5)
    for v in (0, 0.5, 1.0, 1.5, 2.0):
        out += f'<line x1="{X(v)}" y1="{T - 6}" x2="{X(v)}" y2="{B}" stroke="{GRID}"/>' + t(X(v), B + 16, f"{v:.1f}x", 11, SUB, "middle")
    out += f'<line x1="{X(1)}" y1="{T - 6}" x2="{X(1)}" y2="{B}" stroke="{RED}" stroke-dasharray="4 3" stroke-width="1.5"/>'
    for i, (name, comp, dec) in enumerate(FASTER_VS_LIBDEFLATE):
        y = T + i * row
        out += t(L - 10, y + 20, name, 12, INK, "end", "bold" if name == "held-out" else "normal")
        for j, (v, c) in enumerate(((comp, BLUE), (dec, ORANGE))):
            yy = y + 5 + j * 15
            out += f'<rect x="{L}" y="{yy}" width="{X(v) - L:.1f}" height="12" fill="{c}"/>'
            out += (f'<text x="{X(v) + 5:.1f}" y="{yy + 10}" font-size="10.5" fill="{INK}" stroke="#ffffff" '
                    f'stroke-width="3" paint-order="stroke">{v:.2f}</text>')
    out += t(20, B + 40, "AMD EPYC 9R45 (Zen 5), zlib format, warm 기본. 튜닝은 Silesia, Canterbury 에서, held-out 42개 파일은 튜닝에 쓰지 않음", 11, SUB)
    out += t(20, B + 58, "원문: rattle/examples/zlib/benchmark/README.md Results 표의 rattle-faster 열 (preliminary)", 11, SUB)
    return svg(w, h, out, "rattle-faster 의 libdeflate 대비 속도 배수")


FIGS = [("zlib_multiples", fig_zlib_multiples)]


def main(argv):
    global SHOW_NOTE
    if argv[:1] == ["--inline"]:
        out, prefix, SHOW_NOTE = Path(argv[1]), "", False
    else:
        out, prefix = OUT, "rattle_"
    out.mkdir(parents=True, exist_ok=True)
    for name, fn in FIGS:
        (out / f"{prefix}{name}.svg").write_text(fn(), "utf-8")
        print("wrote", out / f"{prefix}{name}.svg")


if __name__ == "__main__":
    main(sys.argv[1:])
