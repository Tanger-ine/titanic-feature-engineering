# Titanic Survival Prediction — Feature Engineering

Titanic 승객 데이터를 활용하여 생존 여부를 예측하고, 결측치 처리, 범주형 인코딩, 스케일링, 파생 변수 생성 및 변수 선택이 분류 모델의 성능에 미치는 영향을 비교한다.

## 1. Dataset

| 항목 | 내용 |
|---|---|
| 데이터셋 | Titanic |
| 데이터 크기 | 891행 × 12열 |
| 예측 대상 | `Survived` (0: 사망, 1: 생존) |
| 학습 / 테스트 | 712 / 179개 |
| 데이터 분할 | Stratified 80:20, random_state=42 |
| 교차검증 | Stratified 5-Fold |

- 수치형 변수: `Pclass`, `Age`, `SibSp`, `Parch`, `Fare`
- 범주형 변수: `Sex`, `Embarked`
- 주요 결측치: `Cabin` 687개, `Age` 177개, `Embarked` 2개
- `Cabin`, `Name`, `Ticket`, `PassengerId`는 모델 입력에서 제외한다.

데이터 출처: [Kaggle Titanic](https://www.kaggle.com/competitions/titanic/data) · [공개 CSV 참조](https://github.com/datasciencedojo/datasets/blob/master/titanic.csv)

실험에 사용한 공개 Titanic CSV 사본은 `data/titanic.csv`에 포함되어 있다. Kaggle 원본과의 바이트 단위 일치 여부는 확인하지 않았다.

## 2. Feature Engineering Pipeline

```text
Raw Data
  ├── Exploratory Data Analysis (EDA)
  └── Stratified Train/Test Split
        └── Pipeline
              ├── Derived Features
              ├── Missing Value Imputation
              ├── Encoding / Scaling
              ├── Feature Selection (optional)
              └── Classification Model
                    └── Evaluation
```

전처리 및 변수 선택은 scikit-learn의 `Pipeline`과 `ColumnTransformer`를 사용하여 학습 데이터 및 교차검증의 각 학습 폴드에서 적합한다.

### Derived Features

| 변수 | 정의 |
|---|---|
| FamilySize | SibSp + Parch + 1 |
| FarePerPerson | Fare / FamilySize |
| IsAlone | FamilySize가 1이면 1, 아니면 0 |

### Experiment Configuration

| 실험 | 수치형 결측치 | 인코딩 | 스케일링 | 변수 선택 |
|---|---|---|---|---|
| Base | 없음 | 없음 | 없음 | 없음 |
| Exp-1 | Mean | One-Hot | Standard | 없음 |
| Exp-2 | Median | Ordinal | MinMax | Top 6 |
| Exp-3 | Most Frequent | One-Hot | Robust | Top 6 |

Base는 결측치가 없는 수치형 변수 4개만 사용한다. Exp-1~3은 파생 변수를 포함하며, 범주형 결측치는 최빈값으로 대체한다. Label 방식의 범주형 인코딩은 `OrdinalEncoder`로 구현한다. 변수 선택은 `SelectKBest(f_classif, k=6)`을 사용한다. 추가적으로 Exp-1을 기준으로 한 번에 하나의 전처리 요소만 변경하는 단일 요인 비교 실험을 수행한다.

## 3. Experimental Results

### 기본 실험 (테스트 F1-score)

| Experiment | Logistic Regression | Random Forest |
|---|---:|---:|
| Base | 0.4615 | 0.4892 |
| Exp-1 | **0.7287** | 0.7121 |
| Exp-2 | 0.7111 | **0.7164** |
| Exp-3 | 0.6923 | 0.7059 |

![Experiment comparison](results/comparison.png)

### GridSearchCV 적용 후 성능

| Metric | Logistic Regression | Random Forest |
|---|---:|---:|
| CV F1-score | 0.7290 | **0.7690** |
| Accuracy | **0.8212** | 0.7989 |
| Precision | **0.8246** | 0.7895 |
| Recall | **0.6812** | 0.6522 |
| F1-score | **0.7460** | 0.7143 |
| ROC-AUC | **0.8523** | 0.8255 |

최종 모델은 학습 데이터의 교차검증 F1-score를 기준으로 Random Forest를 선정하였다. 독립 테스트 데이터에서는 Logistic Regression이 더 높은 성능을 보였다.

### Feature Importance & Explainability

![Feature importance](results/importance.png)

![SHAP summary](results/shap.png)

## 4. Conclusion

- 전체 특성 공학 파이프라인을 적용했을 때 Base 대비 예측 성능이 향상되었다.
- One-Hot Encoding이 모든 모델과 실험 조건에서 항상 우수하지는 않았다.
- 스케일링의 영향은 모델에 따라 다르며, Random Forest에서는 제한적이었다.
- 상위 6개 특성만 사용하는 변수 선택은 학습 성능과 검증 성능의 격차를 일부 줄였지만, 교차검증 F1-score도 감소시켰다.
- 전처리 전략은 모델과 데이터의 특성을 고려하여 교차검증으로 결정해야 한다.

## 5. Project Structure

```text
.
├── data/
│   └── titanic.csv
├── results/
│   ├── experiments.csv
│   ├── tuning.csv
│   ├── selection.csv
│   ├── stats.json
│   └── ... (EDA, 성능 평가 및 설명 가능성 분석 결과)
├── run.py
├── requirements.txt
├── .gitignore
└── README.md
```

## 6. How to Run

Python 3.13 환경에서 실행을 검증하였다.

```bash
python -m pip install -r requirements.txt
python run.py
```

실행 후 EDA 그래프, 실험별 성능 지표, 변수 선택 결과, GridSearchCV 결과 및 SHAP 시각화가 `results/`에 저장된다. 데이터 파일을 함께 사용하면 동일한 입력 데이터와 고정된 랜덤 시드로 실험을 재현할 수 있다.
