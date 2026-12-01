"""
전체 파이프라인 실행 파일.
    python src/main.py
1) 전처리 → 2) 가설별 분석 → 3) 그래프 저장 → 4) 결과표(CSV)와 요약 출력
"""
import sys

import pandas as pd

import analysis as A
import preprocess
import visualize as V
from config import OUTPUT_DIR, PROCESSED_CSV

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 20)
pd.set_option("display.float_format", lambda x: f"{x:,.3f}")


def section(title):
    print("\n" + "=" * 70 + f"\n{title}\n" + "=" * 70)


def main():
    # 1) 전처리: 가공 파일이 이미 있으면 재사용 (원본 재처리는 --rebuild 옵션)
    if PROCESSED_CSV.exists() and "--rebuild" not in sys.argv:
        print(f"[로드] 가공 데이터 사용: {PROCESSED_CSV.name}")
        df = pd.read_csv(PROCESSED_CSV)
    else:
        df = preprocess.run()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # 2) 가설 1: 장르
    section("가설 1. 장르별 숨은 명작 / 대중 명작 비율 (평가 우수 게임 기준, %)")
    genre = A.genre_analysis(df)
    print(genre[["total", "hidden", "popular", "hidden_rate", "popular_rate", "p_value"]])
    genre.to_csv(OUTPUT_DIR / "h1_genre.csv")
    V.plot_genre(genre)

    # 3) 가설 2: 가격, 언어 등 외부 진입장벽
    section("가설 2. 가격·언어·플랫폼 비교 (숨은 명작 vs 대중 명작)")
    num = A.compare_numeric(df, ["Price", "num_languages", "num_key_languages",
                                 "num_platforms", "access_score"])
    binary = A.compare_binary(df, ["is_free", "supports_korean", "supports_chinese",
                                   "multiplayer"])
    print(num, "\n")
    print(binary)
    num.to_csv(OUTPUT_DIR / "h2_numeric.csv")
    binary.to_csv(OUTPUT_DIR / "h2_binary.csv")
    V.plot_price(df)
    V.plot_languages(df, binary)

    access = A.hidden_rate_by(df, "access_score", bins=[0, 0.5, 1, 1.5, 2, 3.01],
                              labels=["0-0.5", "0.5-1", "1-1.5", "1.5-2", "2-3"])
    print("\n접근성 점수 구간별 숨은 명작 비율\n", access)
    V.plot_access(access)

    # 4) 가설 3: 출시 시기
    section("가설 3. 출시 시기 비교")
    print(A.compare_numeric(df, ["release_year", "years_since_release"]))
    by_year = A.hidden_rate_by(df, "release_year")
    print("\n출시 연도별 숨은 명작 비율\n", by_year.tail(12))
    by_year.to_csv(OUTPUT_DIR / "h3_by_year.csv")
    V.plot_release(by_year)

    # 5) 종합: 로지스틱 회귀
    section("종합. 로지스틱 회귀 표준화 계수 (+ 숨은 명작 쪽, - 대중 명작 쪽)")
    coef, acc = A.logistic_importance(df)
    print(coef, f"\n분류 정확도: {acc:.3f}")
    coef.to_csv(OUTPUT_DIR / "logistic_coef.csv")
    V.plot_logistic(coef, acc)

    # 5-1) 보정 분석: 최근 출시 게임은 '아직 유저가 덜 쌓인 것'일 수 있으므로
    #      출시 후 3년 이상 지난 게임만으로 다시 비교해 결과가 유지되는지 확인
    section("보정. 출시 3년 이상 경과 게임만으로 재분석")
    old = df[df["years_since_release"] >= 3]
    print(old["group"].value_counts().to_string(), "\n")
    print(A.compare_numeric(old, ["Price", "num_languages"]))
    print(A.compare_binary(old, ["supports_korean", "supports_chinese", "multiplayer"]))
    coef_old, acc_old = A.logistic_importance(old)
    print("\n로지스틱 계수 (3년 이상)\n", coef_old, f"\n분류 정확도: {acc_old:.3f}")
    coef_old.to_csv(OUTPUT_DIR / "logistic_coef_3yr.csv")

    # 6) 사례
    section("사례. 숨은 명작 예시 (리뷰 500개 이상, 긍정 비율 순)")
    ex = A.example_games(df)
    print(ex.to_string(index=False))
    ex.to_csv(OUTPUT_DIR / "examples.csv", index=False)

    print(f"\n완료. 결과는 {OUTPUT_DIR} 에 저장되었습니다.")


if __name__ == "__main__":
    main()
