import json

from docscreen.core.schemas import ModuleResult
from docscreen.experiments.fusion_ablation import run_fusion_ablation
from docscreen.fusion.features import extract_features, modules_without


def test_pretrained_features_and_ablation() -> None:
    result = ModuleResult("trufor", 0.8, 0.7)
    vector = extract_features([result])
    values = vector.to_dict()

    assert values["trufor.score"] == 0.8
    assert values["trufor.available"] == 1.0
    assert "trufor" not in modules_without("trufor")


def test_fusion_ablation_writes_shap_and_auroc_outputs(tmp_path) -> None:
    rows = []
    labels = []
    for label in (0, 0, 1, 1):
        rows.append(
            [
                ModuleResult("quality", 0.1 if not label else 0.8, 0.9),
                ModuleResult("trufor", 0.1 if not label else 0.9, 0.8),
            ]
        )
        labels.append(label)
    cache = tmp_path / "cache.json"
    cache.write_text(
        json.dumps(
            {
                "labels": labels,
                "rows": [[item.to_dict() for item in row] for row in rows],
            }
        ),
        encoding="utf-8",
    )

    output = run_fusion_ablation(
        cache,
        output_dir=tmp_path / "results",
        ablations=("trufor",),
        seed=42,
    )

    assert output.is_file()
    assert (tmp_path / "results" / "shap_summary.csv").is_file()
    assert (tmp_path / "results" / "shap_documents.json").is_file()
