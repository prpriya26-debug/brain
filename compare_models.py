"""Summarize the metrics produced by evaluate.py."""
import json

from pipeline import NAMES, REPORT


def compare():
    selected = json.loads((REPORT / "selection.json").read_text())["selected"]
    results = json.loads((REPORT / "test.json").read_text())
    lines = ["# Test comparison", "",
             "| Model | Accuracy | Weighted precision | Weighted recall | Weighted F1 | Macro F1 | Lowest recall | ms/image | MiB |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for key, row in results.items():
        w = row["weighted avg"]
        lines.append(f"| {NAMES[key]} | {row['accuracy']:.2%} | {w['precision']:.2%} | "
                     f"{w['recall']:.2%} | {w['f1-score']:.2%} | {row['macro_f1']:.2%} | "
                     f"{row['min_recall']:.2%} | {row['ms_per_image']:.2f} | {row['size_mib']:.2f} |")
    accuracy = max(results, key=lambda k: results[k]["accuracy"])
    fastest = min(results, key=lambda k: results[k]["ms_per_image"])
    balanced = max(results, key=lambda k: (results[k]["macro_f1"], results[k]["min_recall"], results[k]["accuracy"]))
    lines += ["", f"- Highest test accuracy — {NAMES[accuracy]}",
              f"- Fastest in this batch run — {NAMES[fastest]}",
              f"- Highest test macro F1 — {NAMES[balanced]}",
              f"- Streamlit default — {NAMES[selected]}, selected by validation macro F1, "
              "then lowest class recall, then accuracy.", "",
              "Macro F1 measures performance across classes. Timing includes reading cached batches of up to 32 "
              "after warm-up. Results depend on the machine and do not establish clinical reliability."]
    report = "\n".join(lines)
    print(report)
    (REPORT / "comparison.md").write_text(report + "\n", encoding="utf8")


if __name__ == "__main__":
    compare()
