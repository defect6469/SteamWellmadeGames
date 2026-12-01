"""
3단계: 분석 결과 시각화
모든 그래프는 output/ 폴더에 PNG로 저장된다.
(환경에 따라 한글 폰트가 없을 수 있어 그래프 라벨은 영어로 작성)
"""
import matplotlib
matplotlib.use("Agg")   # 화면 없이 파일로만 저장 (서버/터미널 환경에서도 동작)
import matplotlib.pyplot as plt
import numpy as np

from config import OUTPUT_DIR

C_HIDDEN, C_POPULAR, C_MIDDLE = "#2a9d8f", "#e76f51", "#adb5bd"
plt.rcParams.update({"figure.dpi": 120, "axes.spines.top": False,
                     "axes.spines.right": False, "font.size": 10})


def _save(fig, name):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUTPUT_DIR / name
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"[그래프] {path.name}")


def plot_genre(table):
    """가설 1: 장르별 숨은 명작 비율 / 대중 명작 비율."""
    t = table.sort_values("hidden_rate")
    y = np.arange(len(t))
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(y + 0.2, t["hidden_rate"], 0.4, color=C_HIDDEN, label="Hidden gem (owners ≤ 50K)")
    ax.barh(y - 0.2, t["popular_rate"], 0.4, color=C_POPULAR, label="Popular (owners ≥ 500K)")
    ax.set_yticks(y, t.index)
    ax.set_xlabel("Share among well-rated games (%)")
    ax.set_title("H1. Hidden-gem vs popular share by genre")
    ax.legend(loc="lower right", frameon=False)
    _save(fig, "h1_genre.png")


def plot_price(df):
    """가설 2-1: 가격 분포 비교 (박스플롯)."""
    hidden = df[df["group"] == "hidden"]["Price"]
    popular = df[df["group"] == "popular"]["Price"]
    fig, ax = plt.subplots(figsize=(6, 4))
    bp = ax.boxplot([hidden, popular], showfliers=False, patch_artist=True, widths=0.5)
    for patch, c in zip(bp["boxes"], [C_HIDDEN, C_POPULAR]):
        patch.set_facecolor(c)
        patch.set_alpha(0.7)
    ax.set_xticks([1, 2], ["Hidden gem", "Popular"])
    ax.set_ylabel("Price (USD)")
    ax.set_title("H2. Price distribution (outliers hidden)")
    _save(fig, "h2_price.png")


def plot_languages(df, binary_table):
    """가설 2-2: 지원 언어 수 분포 + 주요 언어 지원 비율."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))

    bins = np.arange(1, 32, 1)
    for g, c, label in [("hidden", C_HIDDEN, "Hidden gem"), ("popular", C_POPULAR, "Popular")]:
        ax1.hist(df[df["group"] == g]["num_languages"].clip(upper=30), bins=bins,
                 density=True, alpha=0.6, color=c, label=label)
    ax1.set_xlabel("Number of supported languages")
    ax1.set_ylabel("Proportion of games")
    ax1.set_title("H2. Supported languages")
    ax1.legend(frameon=False)

    rows = ["supports_korean", "supports_chinese", "is_free", "multiplayer"]
    labels = ["Korean", "Simpl. Chinese", "Free to play", "Multiplayer"]
    t = binary_table.loc[rows]
    x = np.arange(len(rows))
    ax2.bar(x - 0.2, t["hidden_%"], 0.4, color=C_HIDDEN, label="Hidden gem")
    ax2.bar(x + 0.2, t["popular_%"], 0.4, color=C_POPULAR, label="Popular")
    ax2.set_xticks(x, labels)
    ax2.set_ylabel("Games with feature (%)")
    ax2.set_title("H2. Feature support rate")
    ax2.legend(frameon=False)
    _save(fig, "h2_languages.png")


def plot_release(rate_by_year):
    """가설 3: 출시 연도별 숨은 명작 비율."""
    r = rate_by_year[rate_by_year["total"] >= 50]   # 표본이 너무 적은 연도는 제외
    fig, ax1 = plt.subplots(figsize=(8, 4))
    ax1.bar(r.index.astype(int), r["total"], color=C_MIDDLE, alpha=0.6, label="# well-rated games")
    ax1.set_ylabel("# well-rated games")
    ax2 = ax1.twinx()
    ax2.plot(r.index.astype(int), r["hidden_rate"], color=C_HIDDEN, marker="o", label="Hidden-gem rate")
    ax2.set_ylabel("Hidden-gem rate (%)", color=C_HIDDEN)
    ax2.set_ylim(0, 100)
    ax1.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
    ax1.set_xlabel("Release year")
    ax1.set_title("H3. Hidden-gem rate by release year")
    _save(fig, "h3_release_year.png")


def plot_access(rate_by_access):
    """접근성 점수 구간별 숨은 명작 비율."""
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(rate_by_access.index.astype(str), rate_by_access["hidden_rate"], color=C_HIDDEN)
    for i, (v, n) in enumerate(zip(rate_by_access["hidden_rate"], rate_by_access["total"])):
        ax.text(i, v + 1, f"{v:.0f}%\n(n={n:,})", ha="center", fontsize=8)
    ax.set_xlabel("Accessibility score (0–3)")
    ax.set_ylabel("Hidden-gem rate (%)")
    ax.set_ylim(0, 100)
    ax.set_title("Hidden-gem rate by accessibility score")
    _save(fig, "access_score.png")


def plot_logistic(coef, acc):
    """로지스틱 회귀 계수 (표준화) — 요인별 영향력 비교."""
    fig, ax = plt.subplots(figsize=(7, 5))
    colors = [C_HIDDEN if v > 0 else C_POPULAR for v in coef]
    ax.barh(coef.index, coef.values, color=colors)
    ax.axvline(0, color="black", lw=0.8)
    ax.set_xlabel("Standardized coefficient\n(+ : more likely hidden gem,  − : more likely popular)")
    ax.set_title(f"Which factors separate hidden gems from popular games? (acc={acc:.2f})")
    _save(fig, "logistic_coef.png")
