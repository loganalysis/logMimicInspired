from data.loader import LogDataLoader


def test_bgl_dash_label_is_normal(tmp_path):
    (tmp_path / "BGL.log").write_text(
        "- 1 date node time node RAS KERNEL INFO normal message\n"
        "KERNERR 2 date node time node RAS KERNEL FATAL alert message\n",
        encoding="utf-8",
    )

    loader = LogDataLoader(str(tmp_path), window_size=1, stride=1)
    _, labels, _ = loader.load_bgl()

    assert labels == [0, 1]
