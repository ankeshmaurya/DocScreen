import numpy as np

from docscreen.layout import PPDocLayoutModule, build_template


def test_ppdoclayout_reports_low_weight_template_disagreement(tmp_path) -> None:
    weights = tmp_path / "model.pdmodel"
    weights.write_bytes(b"mock")
    template = build_template(
        [{"width": 1000, "height": 600, "doc_type": "pan", "photo": [700, 100, 180, 220]}],
        doc_type="pan",
    )

    class MockLayout:
        def predict(self, image):
            return [
                {
                    "boxes": [
                        {
                            "label": "image",
                            "score": 0.92,
                            "coordinate": [100, 100, 280, 320],
                        }
                    ]
                }
            ]

    result = PPDocLayoutModule(
        {"pan": template},
        weights_path=weights,
        loader=lambda path: MockLayout(),
    ).run(
        np.zeros((600, 1000, 3), dtype=np.uint8),
        {"doc_type": "pan", "face_box": [700, 100, 180, 220]},
    )

    assert result.available
    assert result.score <= 0.2
    assert result.details["weight"] == 0.2
    assert any("disagrees" in reason for reason in result.reasons)
    assert result.regions
