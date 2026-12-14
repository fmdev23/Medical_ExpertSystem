"""Vẽ số liệu đã đo trên cùng fixture hội thoại Phase 5.1."""

import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--before", type=Path, required=True)
    parser.add_argument("--after", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    before, after = [json.loads(path.read_text("utf-8")) for path in (args.before, args.after)]
    if before["suite_sha256"] != after["suite_sha256"]:
        raise ValueError("Hai lần đo dùng fixture khác nhau")

    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.family": "DejaVu Sans", "svg.fonttype": "none"})
    a, b = [report["A"]["all"] for report in (before, after)]
    labels = ["F1 triệu chứng", "Trạng thái", "Chi tiết triệu chứng", "Đáp câu hỏi chờ", "Đạt mọi tiêu chí"]
    metrics = []
    for run in (a, b):
        counts = run["counts"]
        metrics.append([100 * run[key] for key in ("symptom_f1", "state_accuracy", "slot_accuracy", "pending_accuracy")]
                       + [100 * counts["passed"] / counts["rows"]])
    fig, ax = plt.subplots(figsize=(9, 4.1), layout="constrained")
    offsets = list(range(len(labels)))
    for shift, values, color, name in ((-.16, metrics[0], "#718397", "Phase 5"),
                                       (.16, metrics[1], "#16665c", "Phase 5.1")):
        bars = ax.barh([y + shift for y in offsets], values, .29, color=color, label=name)
        ax.bar_label(bars, labels=[f"{value:.1f}%".replace(".", ",") for value in values], padding=4, fontsize=9)
    ax.set_yticks(offsets, labels)
    ax.invert_yaxis()
    ax.set_xlim(0, 115)
    ax.set_xlabel("Tỷ lệ trên các điều kiện có nhãn")
    fig.suptitle(f"Đối chiếu hội thoại kỹ thuật · {b['counts']['rows']} lượt", x=.02, ha="left")
    ax.spines[["top", "right", "left"]].set_visible(False)
    fig.legend(*ax.get_legend_handles_labels(), loc="upper right", ncols=2, frameon=False)
    if args.output.exists():
        raise FileExistsError(args.output)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, metadata={"Date": None})
    plt.close(fig)
    if args.output.suffix.lower() == ".svg":
        svg = args.output.read_text(encoding="utf-8")
        args.output.write_text("\n".join(line.rstrip() for line in svg.splitlines()) + "\n",
                               encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
