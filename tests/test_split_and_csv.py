from pathlib import Path

import pandas as pd
import pytest

from lung_utils.split import group_split, random_split, shared_groups

CSV = Path(__file__).resolve().parents[1] / "1_Dataset" / "CSV_Files" / "CSV_CasosSemBBRemovidos.csv"


@pytest.fixture(scope="module")
def df():
    return pd.read_csv(CSV)


def test_random_split_sizes_and_disjoint_rows():
    frame = pd.DataFrame({"id": range(100)})
    train, val, test = random_split(frame, 0.8, 0.1, seed=1)
    assert (len(train), len(val), len(test)) == (80, 10, 10)
    assert not set(train["id"]) & set(test["id"])


def test_random_split_is_reproducible():
    frame = pd.DataFrame({"id": range(50)})
    a = random_split(frame)[2]["id"].tolist()
    b = random_split(frame)[2]["id"].tolist()
    assert a == b


def test_group_split_keeps_groups_together():
    frame = pd.DataFrame({"study": [i // 3 for i in range(60)], "img": range(60)})
    train, val, test = group_split(frame, "study", 0.6, 0.2, seed=3)
    assert len(train) + len(val) + len(test) == 60
    assert not shared_groups([train, val, test], "study")


def test_group_split_missing_column():
    with pytest.raises(KeyError):
        group_split(pd.DataFrame({"a": [1]}), "study")


def test_shared_groups_detects_overlap():
    a = pd.DataFrame({"s": [1, 2]})
    b = pd.DataFrame({"s": [2, 3]})
    assert shared_groups([a, b], "s") == {2}


def test_image_level_split_leaks_studies_in_committed_csv(df):
    """Characterisation: the notebooks split by image, so some studies span train and test."""
    images = df[df.class_name != "atypical"].drop_duplicates("id")[["id", "StudyInstanceUID"]]
    train, _, test = random_split(images.reset_index(drop=True), 0.9, 0.0, seed=42)
    assert len(shared_groups([train, test], "StudyInstanceUID")) > 0
    g_train, _, g_test = group_split(images, "StudyInstanceUID", 0.9, 0.0, seed=42)
    assert not shared_groups([g_train, g_test], "StudyInstanceUID")


def test_csv_boxes_are_inside_resized_image_except_known_case(df):
    boxes = df.dropna(subset=["xmin"])
    assert (boxes[["xmax", "ymax"]] <= 640).all().all()
    assert (boxes.xmax > boxes.xmin).all() and (boxes.ymax > boxes.ymin).all()
    negative = boxes[(boxes.xmin < 0) | (boxes.ymin < 0)]
    assert len(negative) == 1  # one box starts 1 px outside the image (clipped by the XML step)


def test_csv_resized_boxes_match_original_scaling(df):
    boxes = df.dropna(subset=["xmin"])
    assert (boxes.xmin - boxes.xmin_ori * 640 / boxes.width_ori).abs().max() < 1.0
    assert (boxes.ymax - boxes.ymax_ori * 640 / boxes.height_ori).abs().max() < 1.0


def test_csv_labels_are_one_hot_and_negatives_have_no_boxes(df):
    flags = df[["Negative for Pneumonia", "Typical Appearance", "Indeterminate Appearance", "Atypical Appearance"]]
    assert (flags.sum(axis=1) == 1).all()
    assert df[df.class_name == "negative"].xmin.isna().all()
    assert df[df.class_name != "negative"].xmin.notna().all()
