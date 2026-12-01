"""
1단계: 원본 Steam 데이터 전처리
 - 원본 CSV 읽기 (헤더 오류 보정)
 - 필요한 컬럼만 추출, 결측/부적합 데이터 제거
 - 파생 변수 생성 (긍정 비율, 보유자 수치, 출시 연도, 언어 수, 접근성 점수 등)
 - 숨은 명작 / 대중 명작 / 중간 그룹 분류
 - 결과를 data/games_processed.csv 로 저장
"""
import ast
import sys

import numpy as np
import pandas as pd

from config import (RAW_CSV, PROCESSED_CSV, MIN_POSITIVE_RATIO, MIN_REVIEWS,
                    HIDDEN_MAX_OWNERS, POPULAR_MIN_OWNERS, NON_GAME_GENRES,
                    KEY_LANGUAGES)

USE_COLS = ["AppID", "Name", "Release date", "Estimated owners", "Price",
            "Supported languages", "Windows", "Mac", "Linux",
            "Positive", "Negative", "Genres", "Categories"]


def load_raw(path=RAW_CSV):
    """원본 CSV를 읽는다.

    원본 헤더에는 'Discount'와 'DLC count'가 'DiscountDLC count' 하나로 붙어 있어
    데이터(40칸)와 헤더(39칸)의 개수가 맞지 않는다. 그대로 읽으면 모든 컬럼이
    한 칸씩 밀리므로 헤더를 직접 고쳐서 읽는다.
    """
    if not path.exists():
        sys.exit(f"[오류] 원본 파일이 없습니다: {path}\n"
                 "README의 '데이터 준비' 절을 참고해 games.csv를 data/ 폴더에 넣어주세요.")

    cols = pd.read_csv(path, nrows=0).columns.tolist()
    if "DiscountDLC count" in cols:
        i = cols.index("DiscountDLC count")
        cols = cols[:i] + ["Discount", "DLC count"] + cols[i + 1:]
    df = pd.read_csv(path, header=0, names=cols, index_col=False,
                     usecols=USE_COLS, low_memory=False)
    print(f"[로드] 원본 {len(df):,}개 게임")
    return df


def parse_owners(text):
    """'20000 - 50000' 형태의 문자열을 (하한, 상한) 정수로 변환."""
    try:
        low, high = str(text).split("-")
        return int(low.strip()), int(high.strip())
    except ValueError:
        return np.nan, np.nan


def parse_languages(text):
    """"['English', 'Korean']" 형태의 문자열을 리스트로 변환. 실패 시 빈 리스트."""
    try:
        langs = ast.literal_eval(str(text))
        return [l.strip() for l in langs] if isinstance(langs, list) else []
    except (ValueError, SyntaxError):
        return []


def clean(df):
    """결측치, 부적합 데이터 제거."""
    n0 = len(df)

    # 장르가 없는 항목 제거
    df = df.dropna(subset=["Genres"])

    # 게임이 아닌 소프트웨어(유틸리티, 영상 편집 등)만 있는 항목 제거
    def is_game(g):
        genres = set(g.split(","))
        return len(genres - NON_GAME_GENRES) > 0
    df = df[df["Genres"].apply(is_game)]

    # 출시일 파싱 (실패한 항목은 제거)
    df = df.assign(release_date=pd.to_datetime(df["Release date"],
                                               format="mixed", errors="coerce"))
    df = df.dropna(subset=["release_date"])

    # 보유자 수 파싱, '0 - 0'(데이터 없음) 제거
    owners = df["Estimated owners"].apply(parse_owners)
    df = df.assign(owners_low=[o[0] for o in owners],
                   owners_high=[o[1] for o in owners])
    df = df[df["owners_high"] > 0]

    # 리뷰가 하나도 없는 게임은 평가 비율을 계산할 수 없으므로 제거
    df = df[(df["Positive"] + df["Negative"]) > 0]

    print(f"[정제] {n0:,} → {len(df):,}개 (제거 {n0 - len(df):,}개)")
    return df.copy()


def add_features(df):
    """분석용 파생 변수 생성."""
    df["total_reviews"] = df["Positive"] + df["Negative"]
    df["positive_ratio"] = df["Positive"] / df["total_reviews"] * 100
    df["owners_mid"] = (df["owners_low"] + df["owners_high"]) / 2

    # 출시 시기: 데이터셋 내 가장 최근 출시일을 기준 시점으로 경과 연수를 계산
    ref_date = df["release_date"].max()
    df["release_year"] = df["release_date"].dt.year
    df["years_since_release"] = (ref_date - df["release_date"]).dt.days / 365.25

    # 언어
    langs = df["Supported languages"].apply(parse_languages)
    df["num_languages"] = langs.apply(len)
    df["supports_korean"] = langs.apply(lambda l: "Korean" in l)
    df["supports_chinese"] = langs.apply(lambda l: "Simplified Chinese" in l)
    df["num_key_languages"] = langs.apply(lambda l: sum(k in l for k in KEY_LANGUAGES))

    # 가격, 플랫폼
    df["is_free"] = df["Price"] == 0
    df["num_platforms"] = df[["Windows", "Mac", "Linux"]].astype(int).sum(axis=1)

    # 멀티플레이 지원 여부 (Categories 컬럼 기반)
    cats = df["Categories"].fillna("")
    df["multiplayer"] = cats.str.contains("Multi-player|Online PvP|Co-op", regex=True)

    # 접근성 점수 (0~3점): 제안서 4단계의 '접근성 가중치' 변수
    #   언어: 주요 8개 언어 중 지원 비율 (0~1)
    #   가격: 무료 1, $10 이하 0.5, 그 외 0
    #   플랫폼: Windows 외 추가 지원 플랫폼 수 / 2 (0~1)
    price_score = np.select([df["Price"] == 0, df["Price"] <= 10], [1.0, 0.5], 0.0)
    df["access_score"] = (df["num_key_languages"] / len(KEY_LANGUAGES)
                          + price_score
                          + (df["num_platforms"] - 1).clip(lower=0) / 2)
    return df


def classify(df):
    """평가 우수 게임을 보유자 수에 따라 세 그룹으로 분류.

    - hidden  : 숨은 명작  (평가 우수, 보유자 상한 ≤ 5만)
    - popular : 대중 명작  (평가 우수, 보유자 하한 ≥ 50만)
    - middle  : 평가 우수, 그 사이
    - other   : 평가 우수 기준 미달
    """
    good = (df["positive_ratio"] >= MIN_POSITIVE_RATIO) & (df["total_reviews"] >= MIN_REVIEWS)
    df["group"] = "other"
    df.loc[good, "group"] = "middle"
    df.loc[good & (df["owners_high"] <= HIDDEN_MAX_OWNERS), "group"] = "hidden"
    df.loc[good & (df["owners_low"] >= POPULAR_MIN_OWNERS), "group"] = "popular"

    print("[분류] 그룹별 게임 수")
    print(df["group"].value_counts().to_string())
    return df


def run():
    df = load_raw()
    df = clean(df)
    df = add_features(df)
    df = classify(df)

    # 출시일(release_date)은 연도와 경과 연수 계산에만 쓰고 저장하지 않는다
    out_cols = ["AppID", "Name", "release_year", "years_since_release",
                "Price", "is_free", "owners_low", "owners_high", "owners_mid",
                "Positive", "Negative", "total_reviews", "positive_ratio",
                "Genres", "num_languages", "num_key_languages", "supports_korean",
                "supports_chinese", "num_platforms", "multiplayer", "access_score", "group"]
    PROCESSED_CSV.parent.mkdir(parents=True, exist_ok=True)
    # utf-8-sig: 한국어 엑셀에서 열어도 일본어·중국어 게임 이름이 깨지지 않게 저장
    df[out_cols].to_csv(PROCESSED_CSV, index=False, encoding="utf-8-sig")
    print(f"[저장] {PROCESSED_CSV} ({len(df):,}행)")
    return df[out_cols]


if __name__ == "__main__":
    run()
