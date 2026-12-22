"""Draws the one chart from results/ only. Do not edit the images by hand: python chart.py"""
import glob, json
from pathlib import Path
from statistics import mean
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

HERE = Path(__file__).resolve().parent
RES = HERE / "results"
ASSET = HERE.parents[1] / "readings" / "papers" / "assets" / "lightfoot_deletion.svg"
INK, SUB, TRACK, BLUE, ORANGE = "#191919", "#666666", "#eeeeee", "#257de0", "#f47230"


def load(name):
    return json.loads((RES / name).read_text())


def data():
    a = [r for r in (json.loads(Path(f).read_text()) for f in sorted(glob.glob(str(RES / "a_*.json")))) if "set" in r]
    same = mean(1.0 if r["tables"]["entities"]["only_after_delete"] == r["tables"]["entities"]["only_fresh"] == 0 else 0.0 for r in a)
    out = [("같은 추출 결과를 재사용", f"삭제 {len(a)}회, 표 10개의 모든 행이 일치", same, BLUE)]
    for f, label in (("b_C_D.json", "추출을 다시 호출 (온도 0)"), ("b_A_B.json", "추출을 다시 호출 (기본 온도)")):
        r = load(f)
        out.append((label, f"삭제 {len(r['sets'])}회 평균", mean(s["content"]["entity_names"]["jaccard"] for s in r["sets"]), BLUE if f == "b_C_D.json" else ORANGE))
    return out


def main():
    info, rows = load("sets.json"), data()
    plt.rcParams.update({"font.family": "Apple SD Gothic Neo", "svg.fonttype": "path", "svg.hashsalt": "lightfoot"})
    fig = plt.figure(figsize=(10.8, 10.8), dpi=100, facecolor="white")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set(xlim=(0, 1080), ylim=(1080, 0))
    ax.axis("off")
    t = lambda x, y, s, size, c=INK, **k: ax.text(x, y, s, fontsize=size, color=c, va="center", **k)
    t(70, 105, "문서를 지운 그래프는", 38, weight="bold")
    t(70, 170, "새로 만든 그래프와 얼마나 같을까", 38, weight="bold")
    t(70, 238, "양쪽에 모두 있는 엔티티 이름의 비율", 23, SUB)
    for i, (label, sub, v, c) in enumerate(rows):
        y = 335 + i * 200
        t(70, y, label, 27)
        t(1010, y + 2, f"{v * 100:.0f}%", 40, ha="right", weight="bold")
        for w, col in ((940, TRACK), (940 * v, c)):
            ax.add_patch(FancyBboxPatch((70, y + 38), w, 44, boxstyle="round,pad=0,rounding_size=6", fc=col, ec="none"))
        t(70, y + 112, sub, 19, SUB)
    n, d, m = info["passages"], info["delete"], load("extract_A.json")["model"]
    t(70, 950, f"표본: MuSiQue 문서 {n}개를 색인하고 {d}개를 삭제", 20, SUB)
    t(70, 987, f"추출 모델 {m}, 임베딩 bge-base-en-v1.5, 직접 실행", 20, SUB)
    t(70, 1024, "대상: Lightfoot 공개 코드 fbba969 (arXiv 2611.11010)", 20, SUB)
    fig.savefig(HERE / "chart.png", dpi=150, metadata={"Software": None})
    ASSET.parent.mkdir(exist_ok=True)
    fig.savefig(ASSET, metadata={"Date": None, "Title": "삭제 후 그래프와 새 색인이 겹치는 정도", "Description": "생성물. 고치려면 experiments/lightfoot-deletion/chart.py 를 실행"})
    print([(r[0], round(r[2], 4)) for r in rows])


if __name__ == "__main__":
    main()
