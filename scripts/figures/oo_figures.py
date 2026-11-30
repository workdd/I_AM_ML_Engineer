"""Open Ontologies 노트의 그림을 생성한다.

    python scripts/figures/oo_figures.py              readings/repos/assets/oo_*.svg 를 다시 쓴다
    python scripts/figures/oo_figures.py --inline DIR  HTML 보고서용 (접두어, 생성 메모 없이 DIR/<이름>.svg)

SVG 는 손으로 고치지 않는다. 수치는 아래 데이터 절만 쓴다.
  COMMITS       git log --date=format:%Y-%m (커밋 ef583f5, 2026-11-24)
  RELEASES      gh api repos/fabio-rovai/open-ontologies/releases
  READS         이전 노트(2026-10-27, 9e73d95)와 이번 갱신(2026-11-30, ef583f5)의 별 수
  SHACL_W3C     CHANGELOG Unreleased, #418 항목 (W3C SHACL 120건, gated 열)
  REFUTE        docs/lean-certificates.md 와 CHANGELOG Unreleased oo-refute 항목
"""
import sys
from pathlib import Path

FONT = "-apple-system,'Apple SD Gothic Neo','Noto Sans KR',sans-serif"
INK, SUB, GRID = "#1f2328", "#59636e", "#d8dee4"
GRAY, BLUE, GREEN, RED, YELLOW = "#8b949e", "#2563eb", "#1f8a4c", "#c0392b", "#a86b00"
SHOW_NOTE = True
NOTE = "생성: python scripts/figures/oo_figures.py (손으로 고치지 말 것)"
ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "readings" / "repos" / "assets"

COMMITS = [("2026-03", 214), ("2026-04", 21), ("2026-05", 39), ("2026-06", 24), ("2026-07", 40),
           ("2026-08", 195), ("2026-09", 316), ("2026-10", 177), ("2026-11", 222)]
RELEASES = [("2026-09", "v1.2.1~v2.0.1 (7개)"), ("2026-10", "v2.1.0 (10-23)")]
# (월, 라벨, 별 수, 커밋)
READS = [("2026-10", "이전 노트 10-27", 1499, "9e73d95"), ("2026-11", "이번 갱신 11-30", 3135, "ef583f5")]
SINCE_LAST = 274  # git log 9e73d95..ef583f5

# (구분, PASS, FAIL, UNDETERMINED), 120건 중
SHACL_W3C = [("#418 이전", 62, 15, 43), ("#418 이후", 73, 13, 34)]
SHACL_TOTAL = 120

# OWL 2 RL 에서 false 를 결론하는 규칙 → Lean 조건 있음 → 엔진이 감지
REFUTE = [("OWL 2 RL 에서 false 를 결론하는 규칙", 17, GRAY),
          ("Lean 검사기(OOCert.RefuteConditions)에 조건이 있는 규칙", 12, BLUE),
          ("엔진이 감지하고 증명서를 쓰는 규칙", 10, GREEN)]


def svg(w, h, body, title):
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" '
            f'role="img" aria-label="{title}" style="max-width:100%;height:auto;font-family:{FONT}">'
            f'<title>{title}</title><rect width="{w}" height="{h}" fill="#ffffff"/>{body}'
            + (f'<text x="{w-8}" y="{h-6}" font-size="9" fill="{GRAY}" text-anchor="end">{NOTE}</text>' if SHOW_NOTE else "")
            + '</svg>')


def t(x, y, s, size=12, fill=INK, anchor="start", weight="normal"):
    return (f'<text x="{x}" y="{y}" font-size="{size}" fill="{fill}" text-anchor="{anchor}" '
            f'font-weight="{weight}">{s}</text>')


def fig_activity():
    w, h, L, R, T, B = 720, 370, 60, 690, 96, 290
    top = 350
    out = t(20, 28, "월별 커밋 수와 릴리즈, 두 번의 읽기 시점", 15, weight="bold")
    out += t(20, 46, f"git log 기준 총 {sum(c for _, c in COMMITS):,}개. 이전 노트(9e73d95) 이후 커밋 {SINCE_LAST}개", 12, SUB)
    for v in range(0, top + 1, 100):
        y = B - (B - T) * v / top
        out += f'<line x1="{L}" y1="{y}" x2="{R}" y2="{y}" stroke="{GRID}"/>' + t(L - 8, y + 4, v, 10, SUB, "end")
    bw = (R - L) / len(COMMITS)
    xs = {}
    for i, (m, c) in enumerate(COMMITS):
        x = L + bw * i + bw * 0.18
        xs[m] = x + bw * 0.32
        y = B - (B - T) * c / top
        rel = any(m == r for r, _ in RELEASES)
        out += f'<rect x="{x:.1f}" y="{y:.1f}" width="{bw*0.64:.1f}" height="{B-y:.1f}" fill="{BLUE if rel else GRAY}"/>'
        out += t(xs[m], y - 5, c, 10, INK, "middle")
        out += t(xs[m], B + 16, m[2:].replace("-", "."), 10, SUB, "middle")
    for i, (m, label, stars, commit) in enumerate(READS):
        x = xs[m]
        out += f'<line x1="{x}" y1="{B+24}" x2="{x}" y2="{B+34 + 14*i}" stroke="{RED}" stroke-width="2"/>'
        out += t(x + 4, B + 44 + 14 * i, f"{label}: 별 {stars:,} ({commit})", 10, RED, "end")
    out += f'<rect x="{L}" y="62" width="10" height="10" fill="{BLUE}"/>' + t(L + 14, 71, "릴리즈가 나온 달", 11, SUB)
    for m, label in RELEASES:
        out += t(xs[m], 82 if m == "2026-09" else 70, label, 10, BLUE, "middle")
    return svg(w, h, out, "Open Ontologies 월별 커밋 수와 릴리즈")


def fig_shacl_w3c():
    w, L, R, T, row = 720, 110, 690, 84, 46
    h = T + row * len(SHACL_W3C) + 64
    out = t(20, 28, "W3C SHACL 테스트 120건 판정 (gated 열)", 15, weight="bold")
    out += t(20, 46, "SHACL property path 7종을 모두 번역한 #418 전후. CHANGELOG Unreleased", 12, SUB)
    legend = [("PASS", GREEN), ("FAIL", RED), ("UNDETERMINED", GRAY)]
    for i, (n, c) in enumerate(legend):
        out += f'<rect x="{L + i*120}" y="58" width="10" height="10" fill="{c}"/>' + t(L + i * 120 + 14, 67, n, 11, SUB)
    for i, (name, p, f, u) in enumerate(SHACL_W3C):
        y = T + row * i
        out += t(L - 10, y + 20, name, 12, INK, "end", "bold")
        x = L
        for v, c in ((p, GREEN), (f, RED), (u, GRAY)):
            bw = (R - L) * v / SHACL_TOTAL
            out += f'<rect x="{x:.1f}" y="{y}" width="{bw:.1f}" height="28" fill="{c}"/>'
            out += t(x + bw / 2, y + 19, v, 12, "#ffffff", "middle", "bold")
            x += bw
    out += t(L, T + row * len(SHACL_W3C) + 12, "core/path 11건이 모두 PASS 로 바뀌었다. UNDETERMINED 는 실패가 아니라 판정 보류다", 11, SUB)
    return svg(w, h, out, "W3C SHACL 테스트 판정 변화")


def fig_refute_funnel():
    w, L, R, T, row = 720, 20, 700, 70, 44
    h = T + row * len(REFUTE) + 60
    out = t(20, 28, "불만족(clash) 판정 중 증명서를 받을 수 있는 규칙", 15, weight="bold")
    out += t(20, 46, "막대 길이는 규칙 수. 나머지는 증명서 없이 엔진 의견으로만 남는다", 12, SUB)
    top = REFUTE[0][1]
    for i, (name, n, c) in enumerate(REFUTE):
        y = T + row * i
        bw = (R - L - 40) * n / top
        out += f'<rect x="{L}" y="{y}" width="{bw:.1f}" height="30" fill="{c}" opacity="0.9"/>'
        out += t(L + 10, y + 20, f"{n}개", 13, "#ffffff", weight="bold")
        out += t(L + 56, y + 20, name, 12, "#ffffff")
    y = T + row * len(REFUTE) + 6
    out += t(L, y, "Lean 조건이 없는 5개는 oo-refute 가 exit 2 로 거부. cls-maxqc1, cls-maxqc2 는 qualified cardinality 미구현이라 감지하지 않음", 11, SUB)
    return svg(w, h, out, "증명서를 받을 수 있는 clash 규칙 수")


FIGS = [("activity", fig_activity), ("shacl_w3c", fig_shacl_w3c), ("refute_funnel", fig_refute_funnel)]


def main(argv):
    global SHOW_NOTE
    if argv[:1] == ["--inline"]:
        SHOW_NOTE, out, prefix = False, Path(argv[1]), ""
    else:
        out, prefix = OUT, "oo_"
    out.mkdir(parents=True, exist_ok=True)
    for name, fn in FIGS:
        (out / f"{prefix}{name}.svg").write_text(fn(), encoding="utf-8")
        print(out / f"{prefix}{name}.svg")


if __name__ == "__main__":
    main(sys.argv[1:])
