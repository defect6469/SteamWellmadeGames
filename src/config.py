"""
프로젝트 전체에서 사용하는 경로와 분류 기준값을 한 곳에 모아둔 설정 파일.
기준값을 바꾸고 싶으면 이 파일만 수정하면 된다.
"""
from pathlib import Path

# ---------------- 경로 ----------------
ROOT = Path(__file__).resolve().parent.parent
RAW_CSV = ROOT / "data" / "games.csv"            # 원본 데이터 (직접 넣어야 함)
PROCESSED_CSV = ROOT / "data" / "games_processed.csv"  # 가공된 입력 데이터
OUTPUT_DIR = ROOT / "output"                     # 그래프, 결과표 저장 위치

# ---------------- 분류 기준 ----------------
# Steam 기준 '매우 긍정적(Very Positive)'은 긍정 비율 80% 이상 + 리뷰 50개 이상
MIN_POSITIVE_RATIO = 80.0   # 긍정 평가 비율 하한 (%)
MIN_REVIEWS = 50            # 리뷰 수 하한 (너무 적은 리뷰로 100%가 나오는 경우 방지)

HIDDEN_MAX_OWNERS = 50_000      # 숨은 명작: 추정 보유자 상한값이 이 값 이하
POPULAR_MIN_OWNERS = 500_000    # 대중 명작: 추정 보유자 하한값이 이 값 이상

# 게임이 아닌 소프트웨어 장르 (분석에서 제외)
NON_GAME_GENRES = {
    "Utilities", "Design & Illustration", "Animation & Modeling", "Education",
    "Video Production", "Game Development", "Audio Production",
    "Software Training", "Photo Editing", "Web Publishing", "Accounting",
    "Movie", "Documentary", "Episodic", "Short", "Tutorial", "360 Video",
}

# 분석 대상 주요 장르 (게임 수가 충분한 장르만)
MAIN_GENRES = [
    "Indie", "Casual", "Action", "Adventure", "Simulation", "Strategy",
    "RPG", "Free To Play", "Early Access", "Sports", "Racing",
    "Massively Multiplayer",
]

# 주요 시장 언어 (접근성 점수 계산에 사용)
KEY_LANGUAGES = ["English", "Simplified Chinese", "Russian", "Japanese",
                 "Korean", "German", "French", "Spanish - Spain"]
