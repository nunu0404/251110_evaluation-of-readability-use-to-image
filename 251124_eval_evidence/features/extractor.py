"""
Feature extraction utilities for code readability analysis.

The extractor computes 30+ lightweight, interpretable features grouped into
visual layout, naming, structural clarity, cognitive load, comment quality,
and idiomatic pattern proxies.
"""

from __future__ import annotations

import ast
import io
import math
import re
import statistics
import tokenize
from collections import Counter
from typing import Dict, Iterable, List, Tuple

# A small fallback lexicon for dictionary-word detection.
ENGLISH_WORDS: set[str] = {
    "init",
    "data",
    "value",
    "count",
    "index",
    "number",
    "string",
    "length",
    "compute",
    "helper",
    "process",
    "model",
    "train",
    "test",
    "read",
    "write",
    "load",
    "save",
    "score",
    "feature",
    "average",
    "mean",
    "max",
    "min",
    "total",
    "result",
    "output",
    "input",
    "update",
    "cache",
    "buffer",
    "loop",
    "class",
    "function",
    "file",
    "line",
    "token",
    "parse",
    "validate",
    "error",
    "metric",
    "ratio",
    "size",
}

# Common keywords to filter when extracting identifiers heuristically.
RESERVED_KEYWORDS: set[str] = {
    "def",
    "class",
    "return",
    "if",
    "elif",
    "else",
    "for",
    "while",
    "try",
    "except",
    "finally",
    "with",
    "lambda",
    "import",
    "from",
    "as",
    "pass",
    "break",
    "continue",
    "yield",
    "async",
    "await",
    "public",
    "private",
    "protected",
    "static",
    "void",
    "int",
    "float",
    "double",
    "long",
    "short",
    "byte",
    "boolean",
    "char",
    "interface",
    "enum",
    "extends",
    "implements",
    "throws",
    "catch",
    "switch",
    "case",
    "default",
    "new",
    "this",
    "super",
    "package",
}


def _safe_div(numerator: float, denominator: float) -> float:
    """Safely divide two numbers, returning 0 when the denominator is 0."""
    if denominator == 0:
        return 0.0
    return numerator / denominator


def _collect_identifiers(tree: ast.AST) -> List[str]:
    """Collect identifier-like names from an AST."""
    names: List[str] = []

    class _Visitor(ast.NodeVisitor):
        def visit_Name(self, node: ast.Name) -> None:
            names.append(node.id)

        def visit_arg(self, node: ast.arg) -> None:
            if node.arg:
                names.append(node.arg)

        def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
            names.append(node.name)
            self.generic_visit(node)

        def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
            names.append(node.name)
            self.generic_visit(node)

        def visit_ClassDef(self, node: ast.ClassDef) -> None:
            names.append(node.name)
            self.generic_visit(node)

        def visit_Attribute(self, node: ast.Attribute) -> None:
            if node.attr:
                names.append(node.attr)
            self.generic_visit(node)

    _Visitor().visit(tree)
    return names


def _identifier_stats(names: Iterable[str]) -> Dict[str, float]:
    """Compute naming-related statistics from a list of identifiers."""
    names_list = list(names)
    total = len(names_list)
    if total == 0:
        return {
            "identifier_count": 0,
            "unique_identifier_count": 0,
            "unique_identifier_ratio": 0.0,
            "average_identifier_length": 0.0,
            "median_identifier_length": 0.0,
            "dictionary_word_ratio": 0.0,
            "abbreviation_ratio": 0.0,
            "snake_case_ratio": 0.0,
            "camel_case_ratio": 0.0,
            "long_identifier_ratio": 0.0,
            "identifier_entropy": 0.0,
        }

    lengths = [len(n.replace("_", "")) for n in names_list if n]
    unique_count = len(set(names_list))
    snake_case = [n for n in names_list if re.match(r"^[a-z]+(_[a-z0-9]+)+$", n)]
    camel_case = [n for n in names_list if re.match(r"^[A-Z]?[a-z]+(?:[A-Z][a-z0-9]+)+$", n)]

    def _is_dictionary_word(name: str) -> bool:
        parts = [p for p in re.split(r"[_\W]+", name.lower()) if p]
        return any(p in ENGLISH_WORDS for p in parts)

    dictionary_words = [n for n in names_list if _is_dictionary_word(n)]
    abbreviations = [n for n in names_list if len(n.replace("_", "")) <= 3]
    long_identifiers = [n for n in names_list if len(n.replace("_", "")) >= 20]

    length_counter = Counter(lengths)
    total_length = sum(length_counter.values())
    entropy = 0.0
    for count in length_counter.values():
        p = count / total_length
        entropy -= p * math.log2(p)

    return {
        "identifier_count": total,
        "unique_identifier_count": unique_count,
        "unique_identifier_ratio": _safe_div(unique_count, total),
        "average_identifier_length": float(statistics.mean(lengths)),
        "median_identifier_length": float(statistics.median(lengths)),
        "dictionary_word_ratio": _safe_div(len(dictionary_words), total),
        "abbreviation_ratio": _safe_div(len(abbreviations), total),
        "snake_case_ratio": _safe_div(len(snake_case), total),
        "camel_case_ratio": _safe_div(len(camel_case), total),
        "long_identifier_ratio": _safe_div(len(long_identifiers), total),
        "identifier_entropy": entropy,
    }


def _function_lengths(tree: ast.AST) -> List[int]:
    """Return lengths of functions in lines using end_lineno when available."""
    lengths: List[int] = []

    class _Visitor(ast.NodeVisitor):
        def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
            if getattr(node, "lineno", None) is not None and getattr(node, "end_lineno", None) is not None:
                lengths.append(max(1, node.end_lineno - node.lineno + 1))
            self.generic_visit(node)

        def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
            if getattr(node, "lineno", None) is not None and getattr(node, "end_lineno", None) is not None:
                lengths.append(max(1, node.end_lineno - node.lineno + 1))
            self.generic_visit(node)

    _Visitor().visit(tree)
    return lengths


def _parameter_counts(tree: ast.AST) -> List[int]:
    """Return a list with the number of parameters for each function."""
    params: List[int] = []

    class _Visitor(ast.NodeVisitor):
        def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
            total_args = len(getattr(node.args, "args", [])) + len(getattr(node.args, "kwonlyargs", []))
            params.append(total_args)
            self.generic_visit(node)

        def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
            total_args = len(getattr(node.args, "args", [])) + len(getattr(node.args, "kwonlyargs", []))
            params.append(total_args)
            self.generic_visit(node)

    _Visitor().visit(tree)
    return params


def _count_nodes(tree: ast.AST, types: Tuple[type, ...]) -> int:
    """Count AST nodes of specific types."""
    return sum(1 for node in ast.walk(tree) if isinstance(node, types))


def _nesting_depths(tree: ast.AST) -> List[int]:
    """Compute nesting depths across the AST."""
    depths: List[int] = []

    def _visit(node: ast.AST, depth: int) -> None:
        depths.append(depth)
        for child in ast.iter_child_nodes(node):
            _visit(child, depth + 1)

    _visit(tree, 0)
    return depths


def _cyclomatic_complexity(tree: ast.AST) -> int:
    """Approximate cyclomatic complexity from decision nodes."""
    decision_nodes = (
        ast.If,
        ast.For,
        ast.While,
        ast.IfExp,
        ast.Try,
        ast.BoolOp,
        ast.With,
        ast.AsyncWith,
        ast.AsyncFor,
        ast.ExceptHandler,
        ast.comprehension,
    )
    count = 1  # baseline path
    for node in ast.walk(tree):
        if isinstance(node, decision_nodes):
            count += 1
    return count


def _collect_tokens(code: str) -> List[tokenize.TokenInfo]:
    """Tokenize code defensively; fall back to empty on any failure."""
    try:
        return list(tokenize.generate_tokens(io.StringIO(code).readline))
    except Exception:
        return []


def _heuristic_identifiers(code: str) -> List[str]:
    """Language-agnostic identifier extraction using regex."""
    candidates = re.findall(r"\b[A-Za-z_][A-Za-z0-9_]*\b", code)
    return [c for c in candidates if c.lower() not in RESERVED_KEYWORDS]


def _heuristic_comment_stats(lines: List[str]) -> Dict[str, float]:
    """Handle // and /* */ style comments when Python tokenization fails."""
    comment_lines = 0
    inline_comments = 0
    in_block = False
    for line in lines:
        stripped = line.strip()
        if in_block:
            comment_lines += 1
            if "*/" in stripped:
                in_block = False
            continue
        if "/*" in stripped:
            comment_lines += 1
            in_block = "*/" not in stripped
            continue
        if "//" in stripped:
            comment_lines += 1
            if stripped.index("//") > 0:
                inline_comments += 1
            continue
    line_count = max(len(lines), 1)
    return {
        "comment_lines_ratio": _safe_div(comment_lines, line_count),
        "inline_comment_ratio": _safe_div(inline_comments, max(comment_lines, 1)),
        "comment_to_code_ratio": _safe_div(comment_lines, max(line_count - comment_lines, 1)),
    }


def _heuristic_structural_features(
    code: str, lines: List[str]
) -> Tuple[Dict[str, float], List[int], List[int], List[int]]:
    """Language-agnostic structural approximations for non-Python code."""
    class_count = len(re.findall(r"\bclass\b|\binterface\b|\benum\b", code, flags=re.IGNORECASE))
    func_pattern = re.compile(r"\b[A-Za-z_][\w<>\[\]]*\s+[A-Za-z_][\w]*\s*\([^;]*?\)\s*\{")
    func_matches = list(func_pattern.finditer(code))
    function_count = len(func_matches)

    # Approximate function lengths via brace matching from signature lines.
    function_lengths: List[int] = []
    line_count = len(lines)
    i = 0
    while i < line_count:
        line = lines[i]
        if func_pattern.search(line):
            start = i
            depth = 0
            ended = False
            for j in range(i, line_count):
                l = lines[j]
                depth += l.count("{")
                depth -= l.count("}")
                if j > start and depth <= 0:
                    function_lengths.append(j - start + 1)
                    ended = True
                    i = j
                    break
            if not ended:
                function_lengths.append(line_count - start)
        i += 1

    param_counts: List[int] = []
    for match in func_matches:
        signature = match.group(0)
        params = re.search(r"\(([^)]*)\)", signature)
        if params:
            parts = [p for p in params.group(1).split(",") if p.strip()]
            param_counts.append(len(parts))

    if_count = len(re.findall(r"\bif\b", code, flags=re.IGNORECASE))
    for_count = len(re.findall(r"\bfor\b", code, flags=re.IGNORECASE))
    while_count = len(re.findall(r"\bwhile\b", code, flags=re.IGNORECASE))
    try_count = len(re.findall(r"\btry\b|\bcatch\b|\bfinally\b", code, flags=re.IGNORECASE))
    return_count = len(re.findall(r"\breturn\b", code, flags=re.IGNORECASE))
    branch_keywords = (
        if_count
        + for_count
        + while_count
        + len(re.findall(r"\bcase\b", code, flags=re.IGNORECASE))
        + try_count
    )

    depths: List[int] = []
    depth = 0
    for l in lines:
        depth += l.count("{")
        depths.append(depth)
        depth -= l.count("}")

    structural = {
        "function_count": float(function_count),
        "class_count": float(class_count),
        "average_function_length": float(statistics.mean(function_lengths)) if function_lengths else 0.0,
        "max_function_length": float(max(function_lengths)) if function_lengths else 0.0,
        "if_count": float(if_count),
        "for_count": float(for_count),
        "while_count": float(while_count),
        "try_count": float(try_count),
        "comprehension_count": 0.0,
        "cyclomatic_complexity": float(1 + branch_keywords),
        "average_nesting_depth": float(statistics.mean(depths)) if depths else 0.0,
        "parameter_average": float(statistics.mean(param_counts)) if param_counts else 0.0,
        "return_ratio": _safe_div(return_count, max(function_count, 1)),
        "branch_density": _safe_div(if_count + for_count + while_count, max(len(lines), 1)),
    }
    return structural, function_lengths, param_counts, depths


def _heuristic_literal_stats(code: str) -> Dict[str, float]:
    """Approximate literal and magic number usage without AST."""
    numbers = re.findall(r"\b-?\d+(?:\.\d+)?\b", code)
    magic_numbers = [n for n in numbers if n not in {"0", "1", "-1"}]
    return {
        "literal_count": float(len(numbers)),
        "magic_number_ratio": _safe_div(len(magic_numbers), max(len(numbers), 1)),
    }


def _heuristic_operator_density(code: str, line_count: int) -> Dict[str, float]:
    """Approximate operator and token density without Python tokenization."""
    operator_chars = re.findall(r"[+\-*/%<>&|^!?=]+", code)
    tokens = re.findall(r"\b\w+\b", code)
    return {
        "operator_density": _safe_div(len(operator_chars), max(len(tokens), 1)),
        "token_density": _safe_div(len(tokens), max(line_count, 1)),
    }


def _comment_stats(tokens: List[tokenize.TokenInfo], line_count: int) -> Dict[str, float]:
    """Compute comment-related statistics."""
    comment_tokens = [tok for tok in tokens if tok.type == tokenize.COMMENT]
    comment_lines = {tok.start[0] for tok in comment_tokens}
    inline_comments = [tok for tok in comment_tokens if tok.start[1] > 0]

    return {
        "comment_lines_ratio": _safe_div(len(comment_lines), line_count),
        "inline_comment_ratio": _safe_div(len(inline_comments), max(len(comment_tokens), 1)),
        "comment_to_code_ratio": _safe_div(len(comment_lines), max(line_count - len(comment_lines), 1)),
    }


def _literal_stats(tree: ast.AST) -> Dict[str, float]:
    """Count literal occurrences and magic numbers."""
    numeric_literals: List[float] = []
    literal_count = 0

    for node in ast.walk(tree):
        if isinstance(node, ast.Constant):
            literal_count += 1
            if isinstance(node.value, (int, float, complex)):
                numeric_literals.append(node.value)
        elif isinstance(node, (ast.Num, ast.Str, ast.Bytes)):  # type: ignore[attr-defined]
            literal_count += 1
            if isinstance(node.n, (int, float, complex)):  # type: ignore[attr-defined]
                numeric_literals.append(node.n)  # type: ignore[attr-defined]

    magic_numbers = [n for n in numeric_literals if n not in {0, 1, -1}]
    return {
        "literal_count": literal_count,
        "magic_number_ratio": _safe_div(len(magic_numbers), max(len(numeric_literals), 1)),
    }


def _operator_stats(tokens: List[tokenize.TokenInfo], line_count: int) -> Dict[str, float]:
    """Estimate operator density using token stream."""
    operator_tokens = [tok for tok in tokens if tok.type == tokenize.OP]
    non_space_tokens = [
        tok for tok in tokens if tok.type not in (tokenize.NL, tokenize.NEWLINE, tokenize.ENCODING, tokenize.ENDMARKER)
    ]

    token_count = len(non_space_tokens)
    return {
        "operator_density": _safe_div(len(operator_tokens), max(token_count, 1)),
        "token_density": _safe_div(token_count, max(line_count, 1)),
    }


def extract_features_from_code(code: str) -> Dict[str, float]:
    """
    Extract interpretable readability features from a code snippet.

    Args:
        code: Raw source code as a string.

    Returns:
        Dictionary mapping feature name to numeric value.
    """
    lines = code.splitlines() or [""]
    line_lengths = [len(line) for line in lines]
    indent_sizes = [len(re.match(r"^[ \t]*", line).group(0)) for line in lines]  # type: ignore[call-arg]

    blank_lines = [line for line in lines if not line.strip()]
    trailing_whitespace = [line for line in lines if line.rstrip() != line]
    tab_lines = [line for line in lines if "\t" in line]

    try:
        tree = ast.parse(code)
    except SyntaxError:
        tree = None

    tokens = _collect_tokens(code)

    # Visual layout features
    visual_features = {
        "num_lines": len(lines),
        "mean_line_length": float(statistics.mean(line_lengths)) if line_lengths else 0.0,
        "max_line_length": max(line_lengths) if line_lengths else 0,
        "std_line_length": float(statistics.pstdev(line_lengths)) if len(line_lengths) > 1 else 0.0,
        "blank_line_ratio": _safe_div(len(blank_lines), len(lines)),
        "trailing_whitespace_ratio": _safe_div(len(trailing_whitespace), len(lines)),
        "tab_indentation_ratio": _safe_div(len(tab_lines), len(lines)),
        "indentation_std": float(statistics.pstdev(indent_sizes)) if len(indent_sizes) > 1 else 0.0,
        "average_indentation_depth": _safe_div(sum(indent_sizes), len(lines)) / 4.0,
    }

    indent_mode = Counter(indent_sizes).most_common(1)
    dominant_indent = indent_mode[0][0] if indent_mode else 0
    indentation_consistency = _safe_div(sum(1 for size in indent_sizes if size == dominant_indent), len(indent_sizes))
    visual_features["indentation_consistency"] = indentation_consistency

    # Naming features
    naming_features: Dict[str, float] = {
        "identifier_count": 0,
        "unique_identifier_count": 0,
        "unique_identifier_ratio": 0.0,
        "average_identifier_length": 0.0,
        "median_identifier_length": 0.0,
        "dictionary_word_ratio": 0.0,
        "abbreviation_ratio": 0.0,
        "snake_case_ratio": 0.0,
        "camel_case_ratio": 0.0,
        "long_identifier_ratio": 0.0,
        "identifier_entropy": 0.0,
    }
    if tree:
        naming_features = _identifier_stats(_collect_identifiers(tree))
    else:
        naming_features = _identifier_stats(_heuristic_identifiers(code))

    # Structural clarity features
    structural_features: Dict[str, float] = {
        "function_count": 0,
        "class_count": 0,
        "average_function_length": 0.0,
        "max_function_length": 0.0,
        "if_count": 0,
        "for_count": 0,
        "while_count": 0,
        "try_count": 0,
        "comprehension_count": 0,
        "cyclomatic_complexity": 1.0,
        "average_nesting_depth": 0.0,
        "parameter_average": 0.0,
        "return_ratio": 0.0,
        "branch_density": 0.0,
    }
    func_lengths: List[int] = []
    param_counts: List[int] = []
    depths: List[int] = []

    if tree:
        func_lengths = _function_lengths(tree)
        param_counts = _parameter_counts(tree)
        structural_features["function_count"] = _count_nodes(tree, (ast.FunctionDef, ast.AsyncFunctionDef))
        structural_features["class_count"] = _count_nodes(tree, (ast.ClassDef,))
        structural_features["average_function_length"] = (
            float(statistics.mean(func_lengths)) if func_lengths else 0.0
        )
        structural_features["max_function_length"] = max(func_lengths) if func_lengths else 0.0
        structural_features["if_count"] = _count_nodes(tree, (ast.If,))
        structural_features["for_count"] = _count_nodes(tree, (ast.For, ast.AsyncFor))
        structural_features["while_count"] = _count_nodes(tree, (ast.While,))
        structural_features["try_count"] = _count_nodes(tree, (ast.Try,))
        structural_features["comprehension_count"] = _count_nodes(
            tree, (ast.ListComp, ast.DictComp, ast.SetComp, ast.GeneratorExp)
        )
        structural_features["cyclomatic_complexity"] = float(_cyclomatic_complexity(tree))
        depths = _nesting_depths(tree)
        structural_features["average_nesting_depth"] = float(statistics.mean(depths)) if depths else 0.0
        structural_features["parameter_average"] = float(statistics.mean(param_counts)) if param_counts else 0.0
        return_count = _count_nodes(tree, (ast.Return,))
        structural_features["return_ratio"] = _safe_div(return_count, max(structural_features["function_count"], 1))
        total_branches = structural_features["if_count"] + structural_features["for_count"] + structural_features["while_count"]
        structural_features["branch_density"] = _safe_div(total_branches, max(len(lines), 1))
    else:
        structural_features, func_lengths, param_counts, depths = _heuristic_structural_features(code, lines)

    # Cognitive load proxies
    cognitive_features: Dict[str, float] = {
        "literal_count": 0,
        "magic_number_ratio": 0.0,
        "operator_density": 0.0,
        "token_density": 0.0,
    }
    if tree:
        cognitive_features = _literal_stats(tree)
    else:
        cognitive_features = _heuristic_literal_stats(code)
    if tokens:
        cognitive_features.update(_operator_stats(tokens, len(lines)))
    else:
        cognitive_features.update(_heuristic_operator_density(code, len(lines)))
    cognitive_features["unique_identifier_count"] = naming_features.get("unique_identifier_count", 0.0)

    # Comment quality
    if tokens:
        comment_features = _comment_stats(tokens, len(lines))
    else:
        comment_features = _heuristic_comment_stats(lines)
    if tree and structural_features["function_count"] > 0:
        func_nodes = [node for node in ast.walk(tree) if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))]
        funcs_with_docstrings = [node for node in func_nodes if ast.get_docstring(node)]
        comment_features["docstring_coverage"] = _safe_div(
            len(funcs_with_docstrings), max(len(func_nodes), 1)
        )
    else:
        comment_features["docstring_coverage"] = 0.0

    # Idiomatic pattern proxies
    idiomatic_features: Dict[str, float] = {
        "long_function_share": 0.0,
        "long_parameter_share": 0.0,
        "deep_nesting_penalty": 0.0,
    }
    if tree:
        idiomatic_features["long_function_share"] = _safe_div(
            sum(1 for l in func_lengths if l > 50), max(len(func_lengths), 1)
        )
        idiomatic_features["long_parameter_share"] = _safe_div(
            sum(1 for p in param_counts if p > 5), max(len(param_counts), 1)
        )
        idiomatic_features["deep_nesting_penalty"] = _safe_div(
            sum(1 for d in depths if d >= 4), max(len(depths), 1)
        )
    else:
        idiomatic_features["long_function_share"] = _safe_div(
            sum(1 for l in func_lengths if l > 50), max(len(func_lengths), 1)
        )
        idiomatic_features["long_parameter_share"] = _safe_div(
            sum(1 for p in param_counts if p > 5), max(len(param_counts), 1)
        )
        idiomatic_features["deep_nesting_penalty"] = _safe_div(
            sum(1 for d in depths if d >= 4), max(len(depths), 1)
        )

    features: Dict[str, float] = {}
    features.update(visual_features)
    features.update(naming_features)
    features.update(structural_features)
    features.update(cognitive_features)
    features.update(comment_features)
    features.update(idiomatic_features)
    return features


def extract_features_for_dataset(df) -> "pd.DataFrame":
    """
    Apply feature extraction to every row of a DataFrame.

    Args:
        df: pandas DataFrame containing a ``code`` column.

    Returns:
        DataFrame of features aligned with the input rows.
    """
    import pandas as pd  # local import to keep base dependencies light

    if "code" not in df.columns:
        raise KeyError("Input DataFrame must contain a 'code' column.")

    feature_rows: List[Dict[str, float]] = []
    for code in df["code"]:
        feature_rows.append(extract_features_from_code(str(code)))

    features_df = pd.DataFrame(feature_rows)
    if "id" in df.columns:
        features_df.insert(0, "id", df["id"].values)
    return features_df
