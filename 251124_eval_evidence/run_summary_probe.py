"""
LLM summary probe: generate summaries and compute readability sub-metrics without asking LLM to score.

Metrics computed locally:
- s_len_ratio = summary_tokens / code_tokens
- uncertainty_ratio = vague_terms / summary_tokens
- density = core_bullet_count / summary_tokens
- behavior_sim = Jaccard similarity between summary tokens and pseudocode tokens (proxy for fidelity)
- comment_similarity = Jaccard similarity between summary and comment-stripped summary
"""

from __future__ import annotations

import argparse
import os
import random
import re
import time
from typing import Dict, List, Optional

import pandas as pd
import numpy as np
from openai import OpenAI

from utils.io import ensure_dir, load_dataset

UNCERTAIN_PATTERNS = [
    r"\b추측\b",
    r"\b같\b",
    r"\b아마\b",
    r"\b불명확\b",
    r"\b모름\b",
    r"\b추정\b",
    r"\b애매\b",
    r"\bmaybe\b",
    r"\bprobably\b",
    r"\blikely\b",
    r"\bseems\b",
    r"\bappears\b",
    r"\bpossible\b",
    r"\bpossibly\b",
    r"\bunclear\b",
    r"\bnot sure\b",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="LLM summary probe for readability metrics")
    parser.add_argument("--data_path", type=str, required=True, help="Path to readability CSV dataset")
    parser.add_argument("--output_dir", type=str, default="results/summary_probe", help="Output directory")
    parser.add_argument("--sample_size", type=int, default=100, help="Number of snippets to score")
    parser.add_argument("--random_seed", type=int, default=42, help="Random seed for sampling")
    parser.add_argument("--model", type=str, default="gpt-4o-mini", help="OpenAI model name")
    parser.add_argument("--temperature", type=float, default=0.0, help="Decoding temperature")
    parser.add_argument("--api_key_env", type=str, default="OPENAI_API_KEY", help="Env var for API key")
    parser.add_argument("--request_delay", type=float, default=0.2, help="Delay between requests (seconds)")
    parser.add_argument("--max_retries", type=int, default=3, help="Retries per request")
    return parser.parse_args()


SYSTEM_PROMPT = """You summarize code. Return a compact JSON:
summary: concise summary of the code (no extra text)
bullets: 2-6 bullets, each in the form "Input: ... | Process: ... | Output: ..."
pseudocode: brief pseudocode reconstruction of main logic
Only output JSON."""

USER_PROMPT = """Summarize the following code. Provide JSON with keys: summary, bullets (array of strings formatted as "Input: ... | Process: ... | Output: ..."), pseudocode.
Code:
{code}
JSON only."""


def get_client(api_key_env: str) -> OpenAI:
    key = os.environ.get(api_key_env)
    if not key:
        raise RuntimeError(f"API key not found in env var '{api_key_env}'")
    return OpenAI(api_key=key)


def strip_comments(code: str) -> str:
    # remove //... and /*...*/ and #... comments
    code = re.sub(r"//.*", "", code)
    code = re.sub(r"/\*.*?\*/", "", code, flags=re.S)
    code = re.sub(r"#.*", "", code)
    return code


def parse_json_response(text: str) -> Dict[str, object]:
    import json

    try:
        return json.loads(text)
    except Exception:
        # try to extract JSON substring
        m = re.search(r"\{.*\}", text, flags=re.S)
        if m:
            try:
                return json.loads(m.group(0))
            except Exception:
                return {}
        return {}


def tokenize(text: str) -> List[str]:
    return re.findall(r"[A-Za-z0-9_가-힣]+", text.lower())


def jaccard(a: List[str], b: List[str]) -> float:
    set_a, set_b = set(a), set(b)
    if not set_a or not set_b:
        return 0.0
    return len(set_a & set_b) / len(set_a | set_b)


def count_uncertainty(tokens: List[str]) -> int:
    text = " ".join(tokens)
    return sum(len(re.findall(pat, text, flags=re.I)) for pat in UNCERTAIN_PATTERNS)


def embed_texts(texts: List[str]) -> Optional[np.ndarray]:
    try:
        from sentence_transformers import SentenceTransformer

        model = SentenceTransformer("all-MiniLM-L6-v2")
        return model.encode(texts, convert_to_numpy=True, normalize_embeddings=True)
    except Exception:
        return None


def cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    denom = (np.linalg.norm(a) * np.linalg.norm(b))
    if denom == 0:
        return 0.0
    return float(np.dot(a, b) / denom)


def score_item(
    client: OpenAI, model: str, code: str, temperature: float, max_retries: int, delay: float
) -> Dict[str, object]:
    last_text = ""
    for attempt in range(max_retries):
        try:
            resp = client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": USER_PROMPT.format(code=code)},
                ],
                temperature=temperature,
                max_tokens=400,
            )
            last_text = resp.choices[0].message.content or ""
            parsed = parse_json_response(last_text)
            return {"raw": last_text, "parsed": parsed}
        except Exception:
            time.sleep(delay * (attempt + 1))
    return {"raw": last_text, "parsed": {}}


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

    rows = []
    for idx, row in data_df.iterrows():
        code = str(row["code"])
        # first pass with comments
        res = score_item(client, args.model, code, args.temperature, args.max_retries, args.request_delay)
        parsed = res["parsed"]
        summary = parsed.get("summary", "") if isinstance(parsed, dict) else ""
        bullets = parsed.get("bullets", []) if isinstance(parsed, dict) else []
        pseudocode = parsed.get("pseudocode", "") if isinstance(parsed, dict) else ""

        # second pass without comments
        code_nocmt = strip_comments(code)
        res_nc = score_item(client, args.model, code_nocmt, args.temperature, args.max_retries, args.request_delay)
        parsed_nc = res_nc["parsed"]
        summary_nc = parsed_nc.get("summary", "") if isinstance(parsed_nc, dict) else ""

        code_tokens = len(tokenize(code))
        summary_tokens = len(tokenize(summary))
        s_len_ratio = (summary_tokens / code_tokens) if code_tokens > 0 else 0.0
        uncertain_ratio = (
            (count_uncertainty(tokenize(summary)) / summary_tokens) if summary_tokens > 0 else 0.0
        )
        density = (len(bullets) / summary_tokens) if summary_tokens > 0 else 0.0

        # Embedding-based similarity; fallback to Jaccard
        sim_embed = embed_texts([summary, pseudocode]) if summary or pseudocode else None
        if sim_embed is not None and len(sim_embed) == 2:
            behavior_sim = cosine_sim(sim_embed[0], sim_embed[1])
        else:
            behavior_sim = jaccard(tokenize(summary), tokenize(pseudocode))

        sim_embed_c = embed_texts([summary, summary_nc]) if summary or summary_nc else None
        if sim_embed_c is not None and len(sim_embed_c) == 2:
            comment_sim = cosine_sim(sim_embed_c[0], sim_embed_c[1])
        else:
            comment_sim = jaccard(tokenize(summary), tokenize(summary_nc))

        rows.append(
            {
                "id": row.get("id", idx),
                "human_score": row.get("score", None),
                "summary": summary,
                "bullets": " | ".join(bullets) if isinstance(bullets, list) else "",
                "pseudocode": pseudocode,
                "summary_nocmt": summary_nc,
                "s_len_ratio": s_len_ratio,
                "uncertainty_ratio": uncertain_ratio,
                "density": density,
                "behavior_sim": behavior_sim,
                "comment_similarity": comment_sim,
                "raw_response": res["raw"],
                "raw_response_nocmt": res_nc["raw"],
            }
        )
        if (idx + 1) % 10 == 0:
            print(f"[INFO] Processed {idx+1}/{len(data_df)}")

    out_df = pd.DataFrame(rows)
    out_path = os.path.join(args.output_dir, "summary_probe.csv")
    out_df.to_csv(out_path, index=False)
    print(f"[INFO] Saved summary probe results to {out_path}")


if __name__ == "__main__":
    main()
