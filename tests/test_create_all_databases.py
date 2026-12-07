from src.ingestion import create_all_databases as pipeline


def _configure_input_paths(tmp_path, monkeypatch):
    ch_dir = tmp_path / "dataset_CH_load"
    pv_dir = tmp_path / "dataset_DE_PV"
    ch_dir.mkdir()
    pv_dir.mkdir()
    excel_path = tmp_path / "original.xlsx"
    pv_path = pv_dir / "pv_data_raw.csv"
    psrc_path = tmp_path / "gpstrips_filtered.csv"
    for path in (excel_path, pv_path, psrc_path):
        path.touch()

    monkeypatch.setenv("EXCEL_FILE_PATH", str(excel_path))
    monkeypatch.setattr(pipeline, "CH_DIR", ch_dir)
    monkeypatch.setattr(
        pipeline,
        "FILTERED_METER_DIR",
        ch_dir / "smart_meter_data_filtered",
    )
    monkeypatch.setattr(pipeline, "PV_DIR", pv_dir)
    monkeypatch.setattr(pipeline, "PSRC_TRIPS_CSV", psrc_path)

    return ch_dir


def test_pipeline_does_not_require_unfiltered_metadata(tmp_path, monkeypatch):
    ch_dir = _configure_input_paths(tmp_path, monkeypatch)
    raw_dir = ch_dir / "smart_meter_data"
    raw_dir.mkdir()
    (raw_dir / "raw_meter.csv").touch()
    pipeline.FILTERED_METER_DIR.mkdir()
    (pipeline.FILTERED_METER_DIR / "filtered_meter.csv").touch()

    required = pipeline._required_inputs()

    assert ch_dir / "metadata.csv" not in required
    assert ch_dir / "metadata_filtered.csv" not in required
    assert pipeline._missing_inputs() == []


def test_pipeline_requires_filtered_files_not_raw_files(tmp_path, monkeypatch):
    ch_dir = _configure_input_paths(tmp_path, monkeypatch)
    raw_dir = ch_dir / "smart_meter_data"
    raw_dir.mkdir()
    (raw_dir / "raw_meter.csv").touch()
    (ch_dir / "metadata.csv").touch()

    missing = pipeline._missing_inputs()

    assert any("smart_meter_data_filtered" in path for path in missing)
    assert not any(path.endswith("metadata.csv") for path in missing)


def test_filtered_metadata_is_optional_and_validates_filtered_ids(
    tmp_path,
    monkeypatch,
):
    ch_dir = _configure_input_paths(tmp_path, monkeypatch)
    filtered_dir = ch_dir / "smart_meter_data_filtered"
    filtered_dir.mkdir()
    (filtered_dir / "selected_meter.csv").touch()
    (ch_dir / "metadata_filtered.csv").write_text(
        "meter_id;other\nselected_meter;value\n",
        encoding="utf-8",
    )

    pipeline._verify_filtered_load_inputs()

    (ch_dir / "metadata_filtered.csv").unlink()
    pipeline._verify_filtered_load_inputs()
