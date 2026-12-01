# 스팀 '숨은 명작'의 공통 특성 분석

**스팀에서 이용자 평가가 우수하지만 추정 보유자 수가 적은 게임들은 어떤 공통적인 특성을 가지고 있는가?**

2025144044 홍치우

## 개요
Steam 게임 약 12만 개의 데이터에서 평가가 우수한 게임을 아래 두 그룹으로 나눈다.

| 그룹 | 기준 |
|---|---|
| 숨은 명작 (hidden) | 긍정 비율 ≥ 80%, 리뷰 ≥ 50개, 추정 보유자 상한 ≤ 5만 |
| 대중 명작 (popular) | 긍정 비율 ≥ 80%, 리뷰 ≥ 50개, 추정 보유자 하한 ≥ 50만 |

두 그룹을 장르, 가격, 지원 언어, 플랫폼, 출시 시기 기준으로 비교하고 통계 검정과 로지스틱 회귀로 차이를 분석한다.
분류 기준값은 `src/config.py`에서 바꿀 수 있다.

## 폴더 구조
```
├── data/
│   ├── games.csv              # 원본 데이터 (용량 문제로 저장소에 없음, 아래 참고)
│   └── games_processed.csv    # 전처리된 입력 데이터 (포함)
├── src/
│   ├── config.py      # 경로, 분류 기준값
│   ├── preprocess.py  # 원본 읽기 → 정제 → 파생 변수 → 그룹 분류 → 저장
│   ├── analysis.py    # 가설 1~3 검정, 로지스틱 회귀, 사례 추출
│   ├── visualize.py   # 그래프 생성
│   └── main.py        # 전체 실행
├── output/            # 실행 결과 (그래프 PNG, 결과표 CSV)
└── requirements.txt
```

## 실행 방법
Python 3.10 이상에서 동작을 확인했다.

```bash
git clone https://github.com/defect6469/SteamWellmadeGames.git
cd SteamWellmadeGames
python -m venv venv
# Windows: venv\Scripts\activate   /  Mac·Linux: source venv/bin/activate
pip install -r requirements.txt
python src/main.py
```

- 저장소에 들어 있는 `data/games_processed.csv`를 읽어 바로 분석하므로 원본이 없어도 실행된다.
- 결과 그래프와 표는 `output/` 폴더에 저장되고, 수치 요약은 터미널에 출력된다.

### 전처리부터 다시 실행하려면 (선택)
1. [Steam Games Dataset (Hugging Face)](https://huggingface.co/datasets/FronkonGames/steam-games-dataset)에서 `games.csv`를 받아 `data/` 폴더에 넣는다.
2. `python src/main.py --rebuild`를 실행한다.

## 전처리 요약
- 원본 헤더의 `DiscountDLC count`가 실제로는 두 컬럼이라서 모든 컬럼이 한 칸씩 밀려 읽힌다. 헤더를 직접 고쳐서 읽는다.
- 장르 없음, 비게임 소프트웨어(Utilities 등), 출시일 파싱 실패, 보유자 `0 - 0`, 리뷰 0개인 항목을 제거한다. (125,855개 → 81,861개)
- 파생 변수: 긍정 비율, 보유자 하한·상한·중간값, 출시 연도, 경과 연수, 지원 언어 수, 한국어·중국어 지원 여부, 무료 여부, 플랫폼 수, 멀티플레이 여부, 접근성 점수(0~3)

## 사용 기술
pandas (데이터 처리), scipy (Mann-Whitney U, 카이제곱 검정), scikit-learn (로지스틱 회귀), matplotlib (시각화)
