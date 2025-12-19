"""
Meta multi-agent readability scorer with context probing and learned agent weights.

기능 요약:
- 정적 피처 기반 베이스라인 모델 학습(Ridge) → baseline_pred, residual 계산.
- 역할 분리 LLM 에이전트 호출: layout / semantic / rewrite.
- 맥락 프로빙: semantic 에이전트를 여러 시나리오(기본, 급한 핫픽스, 리팩터링 여유, 주니어 독자)로 호출하여 점수 민감도(표준편차)를 외적 요인 신호로 사용.
- rewrite 프록시: 리라이팅 후 정적 피처 프록시 개선 정도를 점수화.
- 메타 회귀(Ridge)로 에이전트 출력 + 감도 피처를 조합해 human_score 예측, 가중치 저장.
- 산출물:
  * sample_scores.csv : 샘플별 에이전트 점수/프록시/감도/예측/정답
  * meta_weights.csv  : 메타 회귀 계수(에이전트 가중치 해석)
  * metrics_meta.csv  : MSE/MAE/Pearson/Spearman

주의: LLM 호출을 포함하므로 OPENAI_API_KEY가 필요합니다.
"""

from __future__ import annotations

import argparse
import difflib
import os
import random
import re
import time
from typing import Dict, List

import numpy as np
import pandas as pd
from openai import OpenAI
from sklearn.linear_model import Ridge
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from features.extractor import extract_features_from_code
from utils.io import ensure_dir, load_dataset
from utils.metrics import (
    mean_absolute_error,
    mean_squared_error,
    pearson_correlation,
    spearman_correlation,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Meta multi-agent readability with context probing")
    parser.add_argument("--data_path", type=str, required=True, help="Path to readability CSV dataset")
    parser.add_argument("--output_dir", type=str, default="results_meta_multiagent", help="Output directory")
    parser.add_argument("--sample_size", type=int, default=80, help="Number of snippets to process")
    parser.add_argument("--random_seed", type=int, default=42, help="Random seed")
    parser.add_argument("--model", type=str, default="gpt-4o-mini", help="OpenAI model for all agents")
    parser.add_argument("--temperature", type=float, default=0.0, help="Decoding temperature")
    parser.add_argument("--api_key_env", type=str, default="OPENAI_API_KEY", help="Env var for API key")
    parser.add_argument("--request_delay", type=float, default=0.3, help="Delay between retries (seconds)")
    parser.add_argument("--max_retries", type=int, default=3, help="Retries per request")
    parser.add_argument("--test_size", type=float, default=0.2, help="Validation split ratio")
    return parser.parse_args()


# 에이전트 프롬프트
LAYOUT_SYSTEM = """You are a code layout readability judge.
Focus ONLY on visual/format cues: indentation consistency, line length, blank lines, whitespace noise, alignment.
Return JSON: { "layout_score": 1-5, "notes": "..." }"""

LAYOUT_USER = """Assess layout readability of the code.
Return JSON with layout_score (1-5) and notes.

Code:
{code}
JSON:"""

SEMANTIC_SYSTEM = """You are a semantic readability judge.
Summarize the code and rate how easy it is to understand its logic and naming.
Return JSON: { "semantic_score": 1-5, "summary": [...], "uncertainty": "..." }"""

SEMANTIC_USER = """Summarize and rate semantic readability for this scenario: {scenario}.
Consider naming clarity, control-flow simplicity, nesting, idioms.
Return JSON with semantic_score (1-5), summary (bullets), uncertainty note.

Code:
{code}
JSON:"""

REWRITE_SYSTEM = """You are a senior engineer. Rewrite the code to maximize readability.
Keep the same behavior. Return code only."""

REWRITE_USER = """Rewrite this code for better readability (clear names, consistent style, shorter lines if reasonable).
Return only the rewritten code.

Code:
{code}
"""

SCENARIOS = [
    "default",
    "urgent bug hotfix under time pressure",
    "ample time for refactoring and cleanup",
    "junior developer needs to understand it quickly",
]


def get_client(env_var: str) -> OpenAI:
    key = os.environ.get(env_var)
    if not key:
        raise RuntimeError(f"API key not found in env var '{env_var}'")
    return OpenAI(api_key=key)


def parse_json_response(text: str) -> Dict[str, object]:
    import json

    try:
        return json.loads(text)
    except Exception:
        m = re.search(r"\{.*\}", text, flags=re.S)
        if m:
            try:
                return json.loads(m.group(0))
            except Exception:
                return {}
        return {}


def call_json_agent(client: OpenAI, model: str, system_prompt: str, user_prompt: str, temperature: float, max_retries: int, delay: float) -> Dict[str, object]:
    last_text = ""
    for attempt in range(max_retries):
        try:
            resp = client.chat.completions.create(
                model=model,
                messages=[{"role": "system", "content": system_prompt}, {"role": "user", "content": user_prompt}],
                temperature=temperature,
                max_tokens=500,
            )
            last_text = resp.choices[0].message.content or ""
            return {"raw": last_text, "parsed": parse_json_response(last_text)}
        except Exception:
            time.sleep(delay * (attempt + 1))
    return {"raw": last_text, "parsed": {}}


def call_rewrite_agent(client: OpenAI, model: str, code: str, temperature: float, max_retries: int, delay: float) -> str:
    last_text = ""
    for attempt in range(max_retries):
        try:
            resp = client.chat.completions.create(
                model=model,
                messages=[{"role": "system", "content": REWRITE_SYSTEM}, {"role": "user", "content": REWRITE_USER.format(code=code)}],
                temperature=temperature,
                max_tokens=900,
            )
            last_text = resp.choices[0].message.content or ""
            return last_text
        except Exception:
            time.sleep(delay * (attempt + 1))
    return last_text


def similarity_ratio(a: str, b: str) -> float:
    return difflib.SequenceMatcher(None, a, b).ratio()


def readability_proxy(feats: Dict[str, float]) -> float:
    # 동일한 휴리스틱 프록시(높을수록 가독성 좋은 것으로 가정)
    return (
        -0.6 * feats.get("mean_line_length", 0.0)
        -0.3 * feats.get("max_line_length", 0.0)
        -0.5 * feats.get("std_line_length", 0.0)
        + 2.5 * feats.get("indentation_consistency", 0.0)
        - 3.0 * feats.get("trailing_whitespace_ratio", 0.0)
        - 1.0 * feats.get("tab_indentation_ratio", 0.0)
        - 0.8 * feats.get("average_indentation_depth", 0.0)
        - 0.5 * feats.get("operator_density", 0.0)
        - 0.5 * feats.get("token_density", 0.0)
        + 0.5 * feats.get("blank_line_ratio", 0.0)
    )


def main() -> None:
    args = parse_args()
    ensure_dir(args.output_dir)
    random.seed(args.random_seed)

    print(f"[INFO] Loading dataset from {args.data_path}")
    data_df = load_dataset(args.data_path)
    if args.sample_size < len(data_df):
        data_df = data_df.sample(n=args.sample_size, random_state=args.random_seed)
    data_df = data_df.reset_index(drop=True)

    client = get_client(args.api_key_env)

    # 정적 피처 & 베이스라인 예측(코드만)
    print("[INFO] Computing static features and baseline model...")
    static_feats = [extract_features_from_code(str(c)) for c in data_df["code"]]
    feats_df = pd.DataFrame(static_feats)
    y = data_df["score"].astype(float)
    X_train, X_val, y_train, y_val = train_test_split(feats_df, y, test_size=args.test_size, random_state=args.random_seed)
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_val_s = scaler.transform(X_val)
    baseline = Ridge(alpha=1.0, random_state=args.random_seed)
    baseline.fit(X_train_s, y_train)
    baseline_pred = baseline.predict(scaler.transform(feats_df))
    residual = y - baseline_pred

    rows: List[Dict[str, object]] = []
    for idx, row in data_df.iterrows():
        code = str(row["code"])
        # Layout
        layout_res = call_json_agent(
            client,
            args.model,
            LAYOUT_SYSTEM,
            LAYOUT_USER.format(code=code),
            args.temperature,
            args.max_retries,
            args.request_delay,
        )
        try:
            layout_score = float(layout_res["parsed"].get("layout_score", None))
        except Exception:
            layout_score = None

        # Semantic with scenarios
        sem_scores = []
        sem_raw_all = []
        for scen in SCENARIOS:
            sem_res = call_json_agent(
                client,
                args.model,
                SEMANTIC_SYSTEM,
                SEMANTIC_USER.format(code=code, scenario=scen),
                args.temperature,
                args.max_retries,
                args.request_delay,
            )
            sem_raw_all.append(sem_res["raw"])
            val = sem_res["parsed"].get("semantic_score", None) if isinstance(sem_res["parsed"], dict) else None
            try:
                sem_scores.append(float(val))
            except Exception:
                sem_scores.append(np.nan)
        sem_scores_arr = np.array(sem_scores, dtype=float)
        semantic_mean = float(np.nanmean(sem_scores_arr)) if np.isfinite(sem_scores_arr).any() else None
        semantic_sensitivity = float(np.nanstd(sem_scores_arr)) if np.isfinite(sem_scores_arr).any() else None

        # Rewrite
        rewritten = call_rewrite_agent(
            client,
            args.model,
            code,
            args.temperature,
            args.max_retries,
            args.request_delay,
        )
        sim = similarity_ratio(code, rewritten) if rewritten else 0.0
        change_ratio = 1.0 - sim
        new_feats = extract_features_from_code(rewritten) if rewritten else {}
        orig_proxy = readability_proxy(static_feats[idx])
        new_proxy = readability_proxy(new_feats) if new_feats else orig_proxy
        rewrite_proxy_score = (1.0 - change_ratio) * 5.0  # 변화 적으면 높게

        rows.append(
            {
                "id": row.get("id", idx),
                "human_score": row["score"],
                "layout_score": layout_score,
                "semantic_mean": semantic_mean,
                "semantic_sensitivity": semantic_sensitivity,
                "rewrite_proxy_score": rewrite_proxy_score,
                "change_ratio": change_ratio,
                "similarity": sim,
                "orig_proxy": orig_proxy,
                "new_proxy": new_proxy,
                "baseline_pred": baseline_pred[idx],
                "residual": residual.iloc[idx],
                "layout_raw": layout_res["raw"],
                "semantic_raw_all": " || ".join(sem_raw_all),
                "rewritten_code": rewritten,
            }
        )

    out_df = pd.DataFrame(rows)
    sample_path = os.path.join(args.output_dir, "sample_scores.csv")
    out_df.to_csv(sample_path, index=False)
    print(f"[INFO] Saved sample scores to {sample_path}")

    # 메타 회귀: 에이전트 출력 + 감도 + baseline_pred -> human_score
    meta_features = out_df[
        [
            "layout_score",
            "semantic_mean",
            "semantic_sensitivity",
            "rewrite_proxy_score",
            "change_ratio",
            "orig_proxy",
            "new_proxy",
            "baseline_pred",
        ]
    ].astype(float)
    # 결측치 처리: 컬럼 평균으로 채움
    # 결측치 처리: 컬럼 평균 -> 남은 NaN은 0으로 대체
    meta_filled = meta_features.fillna(meta_features.mean())
    meta_filled = meta_filled.fillna(0.0)
    meta_mask = meta_filled.notnull().all(axis=1)
    X_meta = meta_filled[meta_mask]
    y_meta = out_df.loc[meta_mask, "human_score"].astype(float)

    meta_scaler = StandardScaler()
    X_meta_s = meta_scaler.fit_transform(X_meta)
    meta_model = Ridge(alpha=0.5, random_state=args.random_seed)
    meta_model.fit(X_meta_s, y_meta)
    y_hat = meta_model.predict(meta_scaler.transform(meta_filled))
    out_df["meta_pred"] = y_hat

    # 메트릭
    metrics = {}
    metrics["mse"] = mean_squared_error(out_df["human_score"], out_df["meta_pred"])
    metrics["mae"] = mean_absolute_error(out_df["human_score"], out_df["meta_pred"])
    metrics["pearson"] = pearson_correlation(out_df["human_score"], out_df["meta_pred"])
    metrics["spearman"] = spearman_correlation(out_df["human_score"], out_df["meta_pred"])
    metrics_path = os.path.join(args.output_dir, "metrics_meta.csv")
    pd.DataFrame([metrics]).to_csv(metrics_path, index=False)
    print(f"[INFO] Saved meta metrics to {metrics_path}")

    # 가중치(계수) 저장
    coef = meta_model.coef_
    weight_df = pd.DataFrame(
        {"feature": meta_features.columns, "weight": coef}
    ).sort_values(by="weight", ascending=False)
    weights_path = os.path.join(args.output_dir, "meta_weights.csv")
    weight_df.to_csv(weights_path, index=False)
    print(f"[INFO] Saved meta weights to {weights_path}")

    # 예측 vs 정답 비교 저장
    preds_path = os.path.join(args.output_dir, "predictions_meta.csv")
    out_df[["id", "human_score", "baseline_pred", "meta_pred"]].to_csv(preds_path, index=False)
    print(f"[INFO] Saved predictions to {preds_path}")


if __name__ == "__main__":
    main()
