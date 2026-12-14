"""Dựng hình báo cáo từ artifact huấn luyện và benchmark đã lưu."""
import argparse
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
LABELS = {
    "logistic_regression": "Logistic Regression", "bernoulli_nb": "BernoulliNB", "linear_svm": "Linear SVM",
    "random_forest": "Random Forest", "mlp": "MLP", "extra_trees": "ExtraTrees", "decision_tree": "Decision Tree",
}


def read(name):
    return json.loads((ROOT / name).read_text("utf-8-sig"))


def render(output):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.family": "DejaVu Sans", "svg.fonttype": "none"})
    output.mkdir(parents=True, exist_ok=False)
    training = read("artifacts/bao-ve-20261204/experiments.json")
    phase4 = read("artifacts/phase4/release/metrics.json")
    model_card = read("data/ddxplus_model_manifest.json")

    figure, plots = plt.subplots(1, 3, figsize=(14, 4.3), layout="constrained")
    for axis, key, name in zip(plots, ("early_diabetes", "acute_inflammations", "ddxplus"),
                              ("UCI Early Diabetes", "UCI Acute Inflammations", "DDXPlus v2")):
        dataset = training["datasets"][key]
        labels = [LABELS[row["model"]] for row in dataset["models"]]
        scores = [row["test"]["macro_f1"] for row in dataset["models"]]
        bars = axis.barh(labels, scores, color=[
            "#176b70" if row["model"] == dataset["selected_model"] else "#becdd4" for row in dataset["models"]])
        axis.bar_label(bars, fmt="%.3f", padding=2, fontsize=8)
        axis.invert_yaxis()
        axis.set(xlim=(0, 1.15), title=name, xlabel="Macro-F1 đánh giá")
        axis.set_xticks([0, .25, .5, .75, 1])
    figure.suptitle("21 tổ hợp đã huấn luyện · Mô hình được chọn tô đậm", fontsize=14)
    figure.savefig(output / "21-to-hop.svg")
    plt.close(figure)

    figure, (sparse, risk) = plt.subplots(1, 2, figsize=(12, 4.3), layout="constrained")
    common = phase4["cohorts"]["common_e0_e5"]["opening"]
    e2 = phase4["cohorts"]["eligible_per_depth"]["opening"]["E2"]
    depths = [f"E{i}" for i in range(1, 6)]
    for key, color, label in (("deployed_nb", "#176b70", "BernoulliNB"),
                              ("logistic_regression", "#cb6b36", "Logistic Regression"),
                              ("linear_svm", "#5275ab", "Linear SVM")):
        sparse.plot(depths, [common[d]["ranking"][key]["macro_f1"] for d in depths],
                    color=color, label=label, marker="o")
    sparse.set(title=f"Dữ kiện thưa trên cùng {common['E5']['rows']} ca", xlabel="Số dấu hiệu quan sát", ylabel="Macro-F1")
    sparse.legend(frameon=False)
    sparse.grid(alpha=.22)
    for key, color, marker, label in (("deployed_nb", "#176b70", "o", "BernoulliNB"),
                                      ("logistic_regression", "#cb6b36", "s", "Logistic Regression"),
                                      ("linear_svm", "#5275ab", "^", "Linear SVM")):
        curve = [row for row in e2["selective"][key]["curve"] if row["selective_risk"] is not None]
        risk.plot([100 * row["coverage"] for row in curve], [100 * row["selective_risk"] for row in curve],
                  color=color, label=label, marker=marker, alpha=.8)
    old = e2["selective"]["deployed_nb"]["historical_policy"]
    kb = e2["selective"]["kb_only_in_scope"]
    risk.scatter([100 * kb["coverage"]], [100 * kb["selective_risk"]], color="#64386f", marker="D", label="KB Phase 4")
    risk.annotate(f"NB lịch sử: {old['correct']}/{old['shown']} đúng", (100 * old["coverage"], 100 * old["selective_risk"]),
                  xytext=(.36, .18), textcoords="axes fraction", arrowprops={"arrowstyle": "->", "lw": .8})
    risk.set(title=f"E2 · {e2['rows']} ca · mốc từ calibration", xlabel="Coverage (%)", ylabel="Selective risk (%)")
    risk.legend(frameon=False, fontsize=8)
    risk.grid(alpha=.22)
    figure.savefig(output / "du-kien-thua-va-coverage.svg")
    figure.savefig(output / "du-kien-thua-va-coverage.png", dpi=180)
    plt.close(figure)

    ddx = training["datasets"]["ddxplus"]
    mlp = next(row for row in ddx["models"] if row["model"] == "mlp")
    layer_one, layer_two = mlp["selected_parameters"]["hidden_layer_sizes"]
    diagram, axis = plt.subplots(figsize=(10.5, 3.1), layout="constrained")
    axis.set_axis_off()
    labels = [f"DictVectorizer\n{model_card['feature_count']} đặc trưng",
              f"Tầng ẩn 1\n{layer_one} neuron · ReLU", f"Tầng ẩn 2\n{layer_two} neuron · ReLU",
              f"Đầu ra\n{model_card['class_count']} lớp · softmax"]
    for i, (x, label) in enumerate(zip((.12, .37, .62, .87), labels)):
        axis.text(x, .53, label, ha="center", va="center", fontsize=11, transform=axis.transAxes,
                  bbox={"boxstyle": "round,pad=.7", "fc": "#e6f0f0", "ec": "#176b70"})
        if i:
            axis.annotate("", xy=(x - .095, .53), xytext=(x - .15, .53), xycoords="axes fraction",
                          arrowprops={"color": "#527078", "arrowstyle": "->"})
    axis.set_title("MLP DDXPlus trong ma trận 21 tổ hợp", fontsize=15)
    axis.text(.5, .11, "Cấu hình từ báo cáo thực nghiệm. Phạm vi nghiên cứu ngoại tuyến.",
              ha="center", transform=axis.transAxes)
    diagram.savefig(output / "mlp-ddxplus.svg")
    plt.close(diagram)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", required=True, type=Path)
    render(cli.parse_args().output)
