"""헨리의 퀀트대학 백테스트 가속 글(2026-12-18) 노트의 그림을 생성한다.

    python scripts/figures/backtest_figures.py              readings/blogs/assets/backtest_*.svg 를 다시 쓴다
    python scripts/figures/backtest_figures.py --inline DIR  HTML 보고서용 (접두어, 생성 메모 없이 DIR/<이름>.svg)

SVG 는 손으로 고치지 않는다. 수치는 원문 본문과 그림에서 옮긴 아래 데이터 절만 쓴다.
"""
import math
import sys
from pathlib import Path

FONT = "-apple-system,'Apple SD Gothic Neo','Noto Sans KR',sans-serif"
INK, SUB, GRID = "#1f2328", "#59636e", "#d8dee4"
GRAY, BLUE, RED, GREEN, ORANGE = "#8b949e", "#2563eb", "#dc2626", "#16a34a", "#d97757"
SHOW_NOTE = True
NOTE = "생성: python scripts/figures/backtest_figures.py, 손으로 고치지 말 것"
ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "readings" / "blogs" / "assets"

# (번호, 방법, 저장 형식, 총시간 초, 읽기 초, 계산 초, 피크 메모리 GB). 읽기와 계산이 통합된 방법은 None
METHODS = [
    ("①", "SQLite 순수 SQL", "sqlite", 163.6, 52.6, 111.0, 0.7),
    ("②", "DuckDB 읽기 + pandas", "sqlite", 68.8, 60.4, 8.3, 6.5),
    ("③", "DuckDB 읽기 + polars", "sqlite", 58.4, 56.3, 1.8, 6.2),
    ("④", "parquet + pandas", "parquet", 15.8, 7.6, 6.9, 9.8),
    ("⑤", "parquet + DuckDB SQL", "parquet", 4.4, 3.8, 0.8, 4.2),
    ("⑥", "parquet + polars lazy", "parquet", 3.5, None, None, 9.5),
    ("⑦", "parquet + DuckDB 읽기 + polars", "parquet", 3.3, 2.1, 2.9, 9.4),
    ("⑧", "parquet + DuckDB 읽기 + polars 스트리밍", "parquet", 3.1, 2.1, 0.9, 4.9),
    ("⑨", "parquet + polars 스트리밍", "parquet", 1.6, None, None, 1.0),
]

# 파라미터 스윕 (설정 9개): 매번 다시, 한 번 읽고 반복, 한 표에 쌓아 한 번에 집계
SWEEP_N, SWEEP_FULL, SWEEP_REUSE, SWEEP_STACK = 9, 29.6, 5.6, 7.7


def sum_gaps():
    """읽기 + 계산 - 총시간 (초). 구간을 따로 공개한 방법만."""
    return {m[0]: round(m[4] + m[5] - m[3], 1) for m in METHODS if m[4] is not None}


def reuse_model():
    """총시간 = 읽기 r + 설정 수 n * 계산 c 로 놓고 스윕 두 측정값에서 r, c 를 푼다."""
    one = SWEEP_FULL / SWEEP_N
    c = (SWEEP_REUSE - one) / (SWEEP_N - 1)
    return one - c, c


def crossover():
    """한 번 읽고 반복이 ⑨를 설정마다 새로 돌리는 것보다 빨라지는 설정 수."""
    r, c = reuse_model()
    return r / (METHODS[-1][3] - c)


def svg(w, h, body, title):
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" '
            f'role="img" aria-label="{title}" style="max-width:100%;height:auto;font-family:{FONT}">'
            f'<title>{title}</title><rect width="{w}" height="{h}" fill="#ffffff"/>{body}'
            + (f'<text x="{w-8}" y="{h-6}" font-size="9" fill="{GRAY}" text-anchor="end">{NOTE}</text>' if SHOW_NOTE else "")
            + '</svg>')


def t(x, y, s, size=12, fill=INK, anchor="start", weight="normal"):
    return (f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{fill}" text-anchor="{anchor}" '
            f'font-weight="{weight}">{s}</text>')


def line(x1, y1, x2, y2, color=GRID, extra=""):
    return f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{color}" {extra}/>'


def fig_tradeoff():
    w, h, L, R, T, B = 760, 460, 70, 730, 80, 390
    fx = lambda s: L + (R - L) * math.log10(s) / math.log10(300)
    fy = lambda g: B - (B - T) * g / 11
    out = t(20, 28, "⑨는 가장 빠르고, 메모리는 ① 다음으로 적다", 15, INK, weight="bold")
    out += t(20, 48, "원문의 총시간과 피크 메모리를 한 평면에 놓음. 왼쪽 아래가 좋다. 가로축은 로그", 12, SUB)
    for s in (1, 3, 10, 30, 100, 300):
        out += line(fx(s), T, fx(s), B) + t(fx(s), B + 18, f"{s}초", 11, SUB, "middle")
    for g in (0, 2, 4, 6, 8, 10):
        out += line(L, fy(g), R, fy(g)) + t(L - 8, fy(g) + 4, f"{g}GB", 11, SUB, "end")
    # 라벨 위치: (dx, dy, anchor)
    pos = {"①": (0, -14, "middle"), "②": (12, -4, "start"), "③": (-12, 14, "end"), "④": (12, 4, "start"),
           "⑤": (12, 12, "start"), "⑥": (12, -10, "start"), "⑦": (12, 14, "start"), "⑧": (12, -4, "start"),
           "⑨": (12, 4, "start")}
    for no, name, store, sec, _, _, gb in METHODS:
        color = GREEN if no == "⑨" else BLUE if store == "parquet" else ORANGE
        dx, dy, a = pos[no]
        out += f'<circle cx="{fx(sec):.1f}" cy="{fy(gb):.1f}" r="6" fill="{color}"/>'
        out += t(fx(sec) + dx, fy(gb) + dy, f"{no} {name}", 11, INK, a, "bold" if no in "①⑨" else "normal")
    out += t((L + R) / 2, B + 38, "총시간", 12, SUB, "middle")
    for x, color, lab in ((20, ORANGE, "SQLite 파일"), (120, BLUE, "parquet 파일"), (226, GREEN, "parquet + polars 스트리밍")):
        out += f'<circle cx="{x + 5}" cy="{h - 22}" r="5" fill="{color}"/>' + t(x + 16, h - 18, lab, 11, SUB)
    return svg(w, h, out, "방법별 총시간과 피크 메모리")


def fig_check():
    rows = [m for m in METHODS if m[4] is not None]
    gaps = sum_gaps()
    w, h, L, y = 760, 130 + 38 * len(rows), 590, 92
    out = t(20, 28, "읽기와 계산을 더해 총시간과 대조하면 ④와 ⑦은 1초 넘게 어긋난다", 15, INK, weight="bold")
    out += t(20, 48, "원문의 총시간 그림과 소요 지점 그림을 대조한 검산. ⑥과 ⑨는 구간이 통합돼 제외", 12, SUB)
    for x, lab, a in ((20, "방법", "start"), (350, "읽기 + 계산", "end"), (450, "총시간", "end"), (L, "차이 (초)", "middle")):
        out += t(x, 78, lab, 12, SUB, a, "bold")
    k = 60
    out += line(L, 86, L, y + 38 * len(rows) - 4, GRAY)
    for no, name, _, sec, rd, cp, _ in rows:
        g = gaps[no]
        color = RED if abs(g) > 1 else GRAY
        out += t(20, y + 18, f"{no} {name}", 12) + t(350, y + 18, f"{rd + cp:.1f}", 12, INK, "end") + t(450, y + 18, f"{sec:.1f}", 12, INK, "end")
        bw = abs(g) * k
        out += f'<rect x="{(L if g >= 0 else L - bw):.1f}" y="{y + 4}" width="{bw:.1f}" height="18" fill="{color}"/>'
        out += t(L + (bw + 6 if g >= 0 else -bw - 6), y + 18, f"{g:+.1f}" if g else "0.0", 12, color, "start" if g >= 0 else "end", "bold")
        y += 38
    return svg(w, h, out, "읽기와 계산 시간의 합과 총시간 대조")


def fig_sweep():
    w, h, L, R, T, B = 760, 420, 60, 560, 80, 350
    rd, c = reuse_model()
    full, stream = SWEEP_FULL / SWEEP_N, METHODS[-1][3]
    fx = lambda n: L + (R - L) * (n - 1) / (SWEEP_N - 1)
    fy = lambda s: B - (B - T) * s / 32
    out = t(20, 28, "설정이 3개 이상이면 가장 빠른 방법을 반복하는 것보다 한 번 읽고 재사용이 빠르다", 15, INK, weight="bold")
    out += t(20, 48, "점은 원문 측정값, 선은 직선 가정으로 추정한 값", 12, SUB)
    for s in (0, 10, 20, 30):
        out += line(L, fy(s), R, fy(s)) + t(L - 8, fy(s) + 4, f"{s}초", 11, SUB, "end")
    for n in range(1, SWEEP_N + 1):
        out += t(fx(n), B + 18, n, 11, SUB, "middle")
    out += t((L + R) / 2, B + 38, "시험하는 설정 수", 12, SUB, "middle")
    for f, color, lab in ((lambda n: full * n, RED, "매번 새로 읽기 (29.6초)"),
                          (lambda n: stream * n, GRAY, f"⑨를 매번 반복 (추정 {stream * SWEEP_N:.1f}초)"),
                          (lambda n: rd + c * n, GREEN, "한 번 읽고 반복 (5.6초)")):
        dash = 'stroke-width="2.5"' + (' stroke-dasharray="5 4"' if color == GRAY else "")
        out += line(fx(1), fy(f(1)), fx(9), fy(f(9)), color, dash)
        out += t(R + 14, fy(f(9)) + 4, lab, 12, color, weight="bold")
    for v, color in ((SWEEP_FULL, RED), (SWEEP_REUSE, GREEN)):
        out += f'<circle cx="{fx(9):.1f}" cy="{fy(v):.1f}" r="5" fill="{color}"/>'
    n = crossover()
    out += line(fx(n), fy(rd + c * n), fx(n), fy(15), INK, 'stroke-dasharray="3 3"')
    out += t(fx(n), fy(15) - 8, f"약 {n:.1f}개에서 교차", 12, INK, "middle", "bold")
    return svg(w, h, out, "설정 수에 따른 파라미터 스윕 총시간 추정")


FIGS = [("tradeoff", fig_tradeoff), ("check", fig_check), ("sweep", fig_sweep)]


def main(argv):
    global SHOW_NOTE
    if argv[:1] == ["--inline"]:
        out, prefix, SHOW_NOTE = Path(argv[1]), "", False
    else:
        out, prefix = OUT, "backtest_"
    out.mkdir(parents=True, exist_ok=True)
    for name, fn in FIGS:
        (out / f"{prefix}{name}.svg").write_text(fn(), "utf-8")
        print("wrote", out / f"{prefix}{name}.svg")


if __name__ == "__main__":
    main(sys.argv[1:])
