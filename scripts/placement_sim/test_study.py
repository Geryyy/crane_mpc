import study


def test_source_cell_deployed_is_a_deployed():
    for model in study.MODELS:
        assert study.flags(model, *study.cells("S")["deployed"]) == study.flags(
            model, *study.cells("A")["deployed"]
        )
