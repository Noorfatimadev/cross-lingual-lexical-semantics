import argparse
import csv
from collections import defaultdict
from pathlib import Path
from typing import Dict, List


def read_csv(path: Path) -> List[Dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def to_float(x: str) -> float:
    try:
        return float(x)
    except Exception:
        return float("nan")


def write_csv(path: Path, rows: List[Dict[str, str]], fieldnames: List[str]) -> None:
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)


def markdown_table(headers: List[str], rows: List[List[str]]) -> str:
    out = []
    out.append("| " + " | ".join(headers) + " |")
    out.append("|" + "|".join(["---"] * len(headers)) + "|")
    for r in rows:
        out.append("| " + " | ".join(r) + " |")
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results_dir", required=True)
    ap.add_argument("--b2_run_name", default="")
    args = ap.parse_args()

    root = Path(args.results_dir)
    b1_files = sorted(root.glob("b1_train_*_eval_all_langs.csv"))
    if args.b2_run_name:
        b2_file = root / f"{args.b2_run_name}_eval_all_langs.csv"
    else:
        b2_candidates = sorted(root.glob("b2_train_*_eval_all_langs.csv"))
        b2_file = b2_candidates[-1] if b2_candidates else root / "b2_train_missing_eval_all_langs.csv"

    if not b1_files:
        raise SystemExit("No B1 eval files found.")
    if not b2_file.exists():
        raise SystemExit("Missing B2 eval file: b2_train_en_de_es_eval_all_langs.csv")

    # Build B1 matrix: rows=train_lang, cols=dev_lang alpha
    dev_langs = []
    matrix = defaultdict(dict)
    b1_no_scores = []

    for fp in b1_files:
        # file name: b1_train_<src>_eval_all_langs.csv
        src = fp.name.replace("b1_train_", "").replace("_eval_all_langs.csv", "")
        rows = read_csv(fp)
        for row in rows:
            lang = row["lang"]
            alpha = to_float(row["krippendorff_alpha"])
            acc = to_float(row["accuracy"])
            matrix[src][lang] = (alpha, acc)
            if lang not in dev_langs:
                dev_langs.append(lang)
            if lang == "no":
                b1_no_scores.append((src, alpha, acc))

    dev_langs = sorted(dev_langs)
    src_langs = sorted(matrix.keys())

    b1_rows_csv = []
    for src in src_langs:
        row = {"train_lang": src}
        for dl in dev_langs:
            a, ac = matrix[src].get(dl, (float("nan"), float("nan")))
            row[f"alpha_{dl}"] = f"{a:.6f}"
            row[f"acc_{dl}"] = f"{ac:.6f}"
        b1_rows_csv.append(row)

    b1_csv = root / "task_b_b1_matrix.csv"
    fields = ["train_lang"] + [f"alpha_{d}" for d in dev_langs] + [f"acc_{d}" for d in dev_langs]
    write_csv(b1_csv, b1_rows_csv, fields)

    # B2 stats (focus on no + all langs)
    b2_rows = read_csv(b2_file)
    b2_map = {r["lang"]: (to_float(r["krippendorff_alpha"]), to_float(r["accuracy"])) for r in b2_rows}

    best_b1_src, best_b1_no_alpha, best_b1_no_acc = sorted(
        b1_no_scores, key=lambda x: x[1], reverse=True
    )[0]
    b2_no_alpha, b2_no_acc = b2_map.get("no", (float("nan"), float("nan")) )

    compare_csv = root / "task_b_b2_vs_best_b1.csv"
    compare_rows = [
        {
            "setup": f"B1 best ({best_b1_src})",
            "no_alpha": f"{best_b1_no_alpha:.6f}",
            "no_acc": f"{best_b1_no_acc:.6f}",
        },
        {
            "setup": f"B2 multilingual ({b2_file.stem.replace('_eval_all_langs', '')})",
            "no_alpha": f"{b2_no_alpha:.6f}",
            "no_acc": f"{b2_no_acc:.6f}",
        },
    ]
    write_csv(compare_csv, compare_rows, ["setup", "no_alpha", "no_acc"])

    # Markdown summary for report
    md = []
    md.append("# Task B Summary\n")
    md.append("## B1: Train-language transfer matrix (Krippendorff alpha)")
    headers = ["train\\dev"] + dev_langs
    table_rows = []
    for src in src_langs:
        row = [src] + [f"{matrix[src].get(dl, (float('nan'),))[0]:.4f}" for dl in dev_langs]
        table_rows.append(row)
    md.append(markdown_table(headers, table_rows))

    md.append("\n## B2 vs Best B1 on Norwegian")
    md.append(
        markdown_table(
            ["setup", "no alpha", "no accuracy"],
            [
                [f"B1 best ({best_b1_src})", f"{best_b1_no_alpha:.4f}", f"{best_b1_no_acc:.4f}"],
                [f"B2 multilingual ({b2_file.stem.replace('_eval_all_langs', '')})", f"{b2_no_alpha:.4f}", f"{b2_no_acc:.4f}"],
            ],
        )
    )

    md.append("\n## Auto conclusions")
    if b2_no_alpha > best_b1_no_alpha:
        md.append("- B2 improved Norwegian alpha over best single-source B1.")
    else:
        md.append("- B2 did not improve over best single-source B1 on Norwegian alpha.")
    md.append(f"- Best B1 source language for Norwegian: `{best_b1_src}`.")

    md_path = root / "task_b_summary.md"
    md_path.write_text("\n".join(md) + "\n", encoding="utf-8")

    print(f"Saved: {b1_csv}")
    print(f"Saved: {compare_csv}")
    print(f"Saved: {md_path}")


if __name__ == "__main__":
    main()
