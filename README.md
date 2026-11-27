# Censoring-Aware Generative Modeling of Startup Funding Trajectories

DATA303 고급기계학습 팀 프로젝트. 스타트업의 투자 이력으로부터 검열을 고려해 향후 3년의 투자 이벤트 경로(라운드 종류·시점·금액, IPO·인수·폐업)를 생성하는 CVAE를 학습하고, 생성 분포에서 **대형 엑싯(IPO 또는 공개된 1억 달러 이상 인수)** 확률을 추정해 투자 후보 선정에 쓴다.

## 실행 순서 (Colab)

1. 이 폴더를 Google Drive `MyDrive/vc_trajectory_v2/`에 올린다. 이전 실행 결과가 있는 `MyDrive/vc_trajectory/`와 출력이 섞이지 않는다. 폴더 이름을 바꾸면 `vctraj/paths.py`의 `PROJECT_OUTPUT_DIR`와 노트북 Setup 셀의 `PROJECT_DIR`도 같이 바꾼다.
2. 노트북을 순서대로 실행한다. 원본 데이터는 공개 공유 링크에서 자동으로 받는다.

| 노트북 | 하는 일 | 런타임 |
|---|---|---|
| `01_data_preparation` | 원본 다운로드, IPO 날짜 복구, 회사·이벤트·스냅샷 생성 | CPU |
| `02_baselines` | 휴리스틱, 로지스틱 회귀, XGBoost | CPU |
| `03_hazard_baseline` | 검열을 다루는 경쟁위험 hazard 모델 | CPU |
| `04_cvae_training` | 메인 CVAE(조건부 prior, 디코더 입력 dropout), ablation, 시드 3개 학습 | GPU |
| `05_cvae_sampling` | 경로 샘플링, 확률 계산, 샘플 수 안정성 | GPU |
| `06_evaluation` | 결과표(부트스트랩 구간), 시드 평균·앙상블, ablation, calibration, 생성 품질 | CPU |
| `07_what_if_and_portfolio_demo` | 조건부 시나리오(Yammer), 포트폴리오 그림 | GPU |

## 폴더

```
vc_trajectory_v2/
├── notebooks/          # 실행 순서만 담당
├── vctraj/             # 핵심 로직
│   ├── paths.py            절대 경로, 공유 링크 다운로드
│   ├── configs.py          토큰, 평가 설정(2010 메인 / 2007 백테스트), 모델·실험 설정
│   ├── data_preparation.py 원본 정리, IPO 날짜 복구
│   ├── features.py         시점 특징(투자자 실적·모멘텀·창업자 이력 포함), 라벨, 전처리
│   ├── data_pipeline.py    데이터 준비 전체 실행·로드
│   ├── baselines.py        휴리스틱, LR, XGBoost
│   ├── hazard_model.py     경쟁위험 hazard 베이스라인
│   ├── dataset.py          시퀀스 텐서
│   ├── models.py           검열 고려 CVAE
│   ├── training.py         학습, 체크포인트 재개
│   ├── sampling.py         경로 샘플링, 시나리오
│   ├── evaluation.py       지표, 부트스트랩, calibration, 포트폴리오 그림용 계산
│   └── experiment_plots.py 그림
└── artifacts/          # (Drive) processed, scores, results, figures
```

## 정의

- **결정 시점**: 2010-01-01(메인), 2007-01-01(보조 백테스트). 특징은 결정 시점 이전 정보만 쓴다.
- **학습 스냅샷**: 결정 시점 이전 매년 1월 1일. 미래는 결정 시점에서 검열한다.
- **대형 엑싯(하한, 메인)**: IPO 또는 금액이 공개된 1억 달러 이상 인수. **상한**: 금액 비공개 인수도 대형으로 셈.
- **분할**: 회사 단위. 하이퍼파라미터는 학습 기간 검증셋으로만 고른다.
- **창업자 이력**: 창업자가 이전에 일한 VC 투자 회사가 결정 시점 전에 엑싯(대형 엑싯)했는지. 정의는 2010 학습 스냅샷의 교차검증으로 골랐다.
- **메인 CVAE**: 업종·주 제외, 창업자 이력 포함, 조건부 prior p(z | 현재 상태), 디코더 입력 dropout 0.25, free bits 0.25. 실행 전에 고정했다.

## 한계

- 2010 테스트셋은 개발 중에 본 테스트셋이다. 2007 백테스트를 보조로 둔다.
- 업종·주는 2013년 스냅샷 값이다. 메인 CVAE는 이를 제외한 버전이고(검증 NLL로 선택), 베이스라인은 포함 버전도 보고한다.
- 창업자 명단은 2013년 인물 테이블이다. 엑싯 시점은 결정 시점 이전만 쓰지만, 잘 기록된 회사일수록 창업자가 더 많이 등록되어 있어 일부 기록 편향이 남을 수 있다. 창업자 수 자체는 특징으로 쓰지 않는다.
- 날짜 정밀도: 연·월만 알려진 날짜가 1월 1일·1일로 기록되어 있다(이벤트의 5.2%가 1월 1일). 학습 기간에는 폐업 기록이 적어 폐업 확률이 과소추정된다.
- 인수 금액 69% 비공개, 기업가치 대부분 없음 → 수익률(IRR, MOIC)은 계산하지 않는다.
- 시나리오는 조건부 예측이며 인과 효과가 아니다. 포트폴리오 그림은 독립 가정의 설명용이다.

데이터: [Kaggle Startup Investments](https://www.kaggle.com/datasets/justinas/startup-investments) (Crunchbase, 2013-12 스냅샷)
