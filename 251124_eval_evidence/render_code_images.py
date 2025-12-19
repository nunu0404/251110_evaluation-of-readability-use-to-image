"""
Render code snippets to PNG images using Pygments for a multimodal baseline.

Outputs:
- images/{id}.png
- text/{id}.txt (optional mirror of code)
"""

from __future__ import annotations

import argparse
import os
import random
import re
from typing import Optional

import pandas as pd
from pygments import highlight
from pygments.formatters import ImageFormatter
from pygments.lexers import get_lexer_by_name, guess_lexer, guess_lexer_for_filename, TextLexer

from utils.io import ensure_dir, load_dataset


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Render code snippets to PNG images for multimodal evaluation")
    parser.add_argument("--data_path", type=str, required=True, help="Path to readability CSV dataset")
    parser.add_argument("--output_dir", type=str, default="results/code_renders", help="Base output directory")
    parser.add_argument("--sample_size", type=int, default=300, help="Number of snippets to render (0 or more than dataset means all)")
    parser.add_argument("--random_seed", type=int, default=42, help="Random seed for sampling")
    parser.add_argument("--style", type=str, default="monokai", help="Pygments style")
    parser.add_argument("--font_size", type=int, default=14, help="Font size for rendering")
    parser.add_argument("--line_numbers", action="store_true", help="Render with line numbers")
    parser.add_argument("--lexer", type=str, default="", help="Force a lexer name (e.g., java, python); if empty, guess.")
    parser.add_argument("--max_line_length", type=int, default=240, help="Clip lines longer than this for rendering")
    return parser.parse_args()


def slugify(value: str) -> str:
    value = str(value)
    value = re.sub(r"[^\w\-\.]+", "_", value)
    value = re.sub(r"_+", "_", value).strip("_")
    return value or "sample"


def choose_lexer(code: str, forced: str) -> object:
    if forced:
        try:
            return get_lexer_by_name(forced)
        except Exception:
            return TextLexer()
    try:
        return guess_lexer(code)
    except Exception:
        try:
            return guess_lexer_for_filename("snippet.py", code)
        except Exception:
            return TextLexer()


def render_code_to_image(
    code: str, lexer_name: str, style: str, font_size: int, line_numbers: bool, max_line_length: int
) -> bytes:
    code = "\n".join(line[:max_line_length] for line in code.splitlines())
    lexer = choose_lexer(code, lexer_name)
    formatter = ImageFormatter(
        style=style,
        font_size=font_size,
        line_numbers=line_numbers,
        line_number_bg="#1e1e1e",
        line_number_fg="#888888",
        line_number_pad=6,
        image_pad=8,
    )
    return highlight(code, lexer, formatter)


def main() -> None:
    args = parse_args()
    random.seed(args.random_seed)

    base_out = args.output_dir
    images_dir = os.path.join(base_out, "images")
    text_dir = os.path.join(base_out, "text")
    ensure_dir(images_dir)
    ensure_dir(text_dir)

    df = load_dataset(args.data_path)
    if 0 < args.sample_size < len(df):
        df = df.sample(n=args.sample_size, random_state=args.random_seed)
    df = df.reset_index(drop=True)

    print(f"[INFO] Rendering {len(df)} snippets to {images_dir}")
    for idx, row in df.iterrows():
        code = str(row["code"])
        code_id = row.get("id", f"sample_{idx}")
        slug = slugify(code_id)

        png_bytes = render_code_to_image(
            code=code,
            lexer_name=args.lexer,
            style=args.style,
            font_size=args.font_size,
            line_numbers=args.line_numbers,
            max_line_length=args.max_line_length,
        )
        img_path = os.path.join(images_dir, f"{slug}.png")
        with open(img_path, "wb") as f:
            f.write(png_bytes)

        txt_path = os.path.join(text_dir, f"{slug}.txt")
        with open(txt_path, "w", encoding="utf-8") as f:
            f.write(code)

        if (idx + 1) % 20 == 0:
            print(f"[INFO] Rendered {idx + 1}/{len(df)}")

    print(f"[INFO] Completed rendering. Images at: {images_dir}")


if __name__ == "__main__":
    main()
