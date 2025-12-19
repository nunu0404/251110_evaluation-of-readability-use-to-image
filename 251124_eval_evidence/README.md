# Human-Aligned Code Readability

End-to-end pipeline for extracting readability features from code and training a linear model aligned to human scores.

## Project Layout
- `features/extractor.py` — 30+ interpretable readability features grouped by visual, naming, structure, cognitive load, comments, and idioms.
- `models/linear_readability_model.py` — Thin wrapper around `sklearn` linear regression with weight inspection.
- `utils/io.py` — Data loading and weight saving helpers.
- `utils/metrics.py` — MSE/MAE plus Pearson and Spearman correlations.
- `run_experiment.py` — CLI to run the full pipeline.
- `data/` — Place `readability_dataset.csv` here (not tracked).
- `results/` — Outputs for weights and metrics.

## Data Format
CSV with columns:
- `id` (optional): snippet identifier
- `code` (str): source code snippet
- `score` (float): human readability score

Example row:
```csv
id,code,score
42,"def add(a, b):\n    return a + b",4.2
```

## Running the Experiment
Install dependencies:
```bash
pip install -r requirements.txt
```

Run the pipeline (ElasticNet + 표준화가 기본값):
```bash
python run_experiment.py --data_path data/readability_dataset.csv --output_dir results --test_size 0.2
# 순수 선형 회귀가 필요하면:
python run_experiment.py --data_path data/readability_dataset.csv --output_dir results --model_type linear
# K-fold 교차검증(예: 5-fold):
python run_experiment.py --data_path data/readability_dataset.csv --output_dir results --cv_folds 5
# 가중치 안정성 실험(예: 5회 반복, top-10 overlap):
python run_experiment.py --data_path data/readability_dataset.csv --output_dir results --model_type linear --stability_runs 5 --stability_top_k 10
# 그룹별 ablation(F1~F6):
python run_experiment.py --data_path data/readability_dataset.csv --output_dir results --run_ablation
```

Outputs:
- `results/weights_linear.csv` — learned feature weights (mean if CV).
- `results/weights_linear_std.csv` — fold별 가중치 표준편차(CV 시).
- `results/weights_linear_normalized.csv` — |가중치| 합을 1로 정규화한 값(해석용).
- `results/metrics.csv` — 단일 분할 시 한 줄, CV 시 mean/std 두 줄.
- `results/feature_correlations.csv` — 각 특성 vs 점수의 Pearson/Spearman 상관(단일 특성 기준).
- `results/stability/*` — 반복 분할 가중치/요약(top-k overlap, weight Spearman).
- `results/ablation/*` — F1~F6 그룹별 특성 제거 후 성능 변화.

Notes:
- Python 코드가 아니어도 주석(`//`, `/* */`), 중괄호, 키워드 기반으로 구조/네이밍/복잡도 관련 휴리스틱을 적용해 특성을 계산합니다.
- ElasticNet은 특성 다중공선성을 완화하고 가중치 해석을 안정화하기 위해 기본 적용됩니다. 알파/`l1_ratio`는 CLI 인자로 조정 가능합니다.
