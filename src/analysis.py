"""
2단계: 가설 검증 분석
 - 가설 1: 장르에 따라 숨은 명작 비율이 다르다
 - 가설 2: 가격·지원 언어 등 외부적 진입장벽이 유입을 막는다
 - 가설 3: 출시 시기·경과 기간에 따라 보유자 수가 다르다
 - 종합: 로지스틱 회귀로 어떤 요인이 '숨은 명작 vs 대중 명작'을 가장 잘 구분하는지 비교

통계 검정
 - 연속형 변수 (가격, 언어 수 등): Mann-Whitney U 검정 (정규분포 가정 불필요)
 - 범주형 변수 (무료 여부, 한국어 지원 등): 카이제곱 검정
"""
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from config import MAIN_GENRES

GOOD_GROUPS = ["hidden", "middle", "popular"]   # 평가 우수 게임 전체


def split_groups(df):
    """숨은 명작과 대중 명작 두 그룹만 반환."""
    return df[df["group"] == "hidden"], df[df["group"] == "popular"]


# ------------------------------------------------------------------ 가설 1
def genre_analysis(df):
    """장르별로 평가 우수 게임 중 숨은 명작 / 대중 명작이 차지하는 비율을 계산.

    한 게임이 여러 장르를 가질 수 있으므로 장르 문자열을 쪼개 장르별로 집계한다.
    """
    good = df[df["group"].isin(GOOD_GROUPS)].copy()
    good["genre"] = good["Genres"].str.split(",")
    good = good.explode("genre", ignore_index=True)
    good = good[good["genre"].isin(MAIN_GENRES)]

    table = pd.crosstab(good["genre"], good["group"])
    table["total"] = table.sum(axis=1)
    table["hidden_rate"] = table["hidden"] / table["total"] * 100
    table["popular_rate"] = table["popular"] / table["total"] * 100

    # 장르별 카이제곱: 해당 장르 여부 × (숨은/대중) 관계가 유의한가
    hp = df[df["group"].isin(["hidden", "popular"])]
    pvals = {}
    for g in table.index:
        has = hp["Genres"].str.split(",").apply(lambda l: g in l)
        ct = pd.crosstab(has, hp["group"])
        pvals[g] = stats.chi2_contingency(ct)[1] if ct.shape == (2, 2) else np.nan
    table["p_value"] = pd.Series(pvals)
    return table.sort_values("hidden_rate", ascending=False)


# ------------------------------------------------------------------ 가설 2, 3
def compare_numeric(df, cols):
    """연속형 변수를 두 그룹 간 비교 (중앙값, 평균, Mann-Whitney p값)."""
    hidden, popular = split_groups(df)
    rows = []
    for c in cols:
        a, b = hidden[c].dropna(), popular[c].dropna()
        p = stats.mannwhitneyu(a, b, alternative="two-sided").pvalue
        rows.append({"variable": c,
                     "hidden_median": a.median(), "popular_median": b.median(),
                     "hidden_mean": a.mean(), "popular_mean": b.mean(),
                     "p_value": p})
    return pd.DataFrame(rows).set_index("variable")


def compare_binary(df, cols):
    """True/False 변수를 두 그룹 간 비교 (비율 %, 카이제곱 p값)."""
    hp = df[df["group"].isin(["hidden", "popular"])]
    rows = []
    for c in cols:
        ct = pd.crosstab(hp[c], hp["group"])
        p = stats.chi2_contingency(ct)[1]
        rate = hp.groupby("group")[c].mean() * 100
        rows.append({"variable": c, "hidden_%": rate["hidden"],
                     "popular_%": rate["popular"], "p_value": p})
    return pd.DataFrame(rows).set_index("variable")


def hidden_rate_by(df, col, bins=None, labels=None):
    """평가 우수 게임 중 숨은 명작 비율을 특정 변수 구간별로 계산."""
    good = df[df["group"].isin(GOOD_GROUPS)].copy()
    key = pd.cut(good[col], bins=bins, labels=labels, right=False) if bins is not None else good[col]
    out = good.groupby(key, observed=True)["group"].agg(
        total="size", hidden_rate=lambda s: (s == "hidden").mean() * 100)
    return out


# ------------------------------------------------------------------ 종합
FEATURES = ["Price", "is_free", "num_languages", "supports_korean",
            "supports_chinese", "num_platforms", "multiplayer",
            "years_since_release", "genre_Indie", "genre_Casual",
            "genre_Action", "genre_RPG", "genre_Strategy", "genre_Simulation"]


def logistic_importance(df):
    """숨은 명작(1) vs 대중 명작(0)을 로지스틱 회귀로 분류.

    변수를 표준화했으므로 계수의 크기를 '영향력 크기'로 비교할 수 있다.
    양수 계수 = 값이 클수록 숨은 명작일 가능성 ↑ (= 유저가 적을 가능성 ↑)
    """
    hp = df[df["group"].isin(["hidden", "popular"])].copy()
    for g in ["Indie", "Casual", "Action", "RPG", "Strategy", "Simulation"]:
        hp[f"genre_{g}"] = hp["Genres"].str.split(",").apply(lambda l: g in l)

    X = hp[FEATURES].astype(float)
    y = (hp["group"] == "hidden").astype(int)
    X_std = StandardScaler().fit_transform(X)

    # 두 그룹의 크기 차이(약 5.6:1)를 보정하기 위해 class_weight='balanced' 사용
    model = LogisticRegression(max_iter=1000, class_weight="balanced")
    model.fit(X_std, y)
    acc = model.score(X_std, y)

    coef = pd.Series(model.coef_[0], index=FEATURES).sort_values()
    return coef, acc


def example_games(df, n=10):
    """보고서에 사례로 쓸 숨은 명작 예시 (리뷰가 많고 긍정 비율이 높은 순)."""
    hidden = df[df["group"] == "hidden"]
    cols = ["Name", "release_year", "Price", "positive_ratio", "total_reviews",
            "owners_low", "owners_high", "num_languages", "Genres"]
    return (hidden.sort_values(["positive_ratio", "total_reviews"], ascending=False)
            .query("total_reviews >= 500")[cols].head(n))
