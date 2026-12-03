"""Static checks on the notebook sources (no kernel, no data, no models)."""

import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOKS = sorted(p for p in ROOT.rglob("*.ipynb") if ".ipynb_checkpoints" not in p.parts)


def _code_cells(path):
    nb = json.loads(path.read_text(encoding="utf8"))
    return ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]


def _source(path):
    return "\n".join(_code_cells(path))


def _active_lines(path):
    """Code lines that are not comments."""
    return [ln for ln in _source(path).splitlines() if not ln.lstrip().startswith("#")]


@pytest.mark.parametrize("path", NOTEBOOKS, ids=lambda p: p.relative_to(ROOT).as_posix())
def test_code_cells_compile(path):
    for i, src in enumerate(_code_cells(path)):
        if any(ln.lstrip().startswith(("!", "%")) for ln in src.splitlines()):
            continue  # IPython magics are not valid Python
        compile(src, "%s[cell %d]" % (path.name, i), "exec")


def test_no_shell_true_in_active_code():
    for path in NOTEBOOKS:
        assert not [ln for ln in _active_lines(path) if "shell=True" in ln], path.name


def test_no_dataframe_append_or_chained_loc_assignment():
    for path in NOTEBOOKS:
        for ln in _active_lines(path):
            assert "df_train_processed.append(" not in ln, path.name
            assert "].loc[" not in ln or "==" not in ln.split("].loc[")[0], (path.name, ln)


def test_groupby_selection_uses_a_list():
    for path in NOTEBOOKS:
        assert "as_index=False)['" not in _source(path), path.name


def test_yolox_eval_argument_typo_fixed():
    for path in NOTEBOOKS:
        assert "yolox_voc_s.python3" not in _source(path), path.name


def test_nms_notebook_imports_os_before_use():
    src = _source(ROOT / "Detector" / "NMS_Others.ipynb")
    assert src.index("import os") < src.index("os.getcwd()")


def test_histogram_equalisation_is_vectorised():
    src = _source(ROOT / "1_Dataset" / "resize_preproc.ipynb")
    assert "for p in img_list" not in src
    assert "transform_map[img_list]" in src


def test_ensemble_notebook_skips_blank_lines():
    src = _source(ROOT / "Detector" / "Ensemble" / "EnsembleModel.ipynb")
    assert src.count("if l.strip()") == 3


def test_label_files_parse_with_split_and_portable_ids():
    for rel in ("Detector/Ensemble/EnsembleModel.ipynb", "Detector/Ensemble/Test_Evaluation.ipynb", "Detector/YoloV5/GerarLabels.ipynb"):
        src = _source(ROOT / rel)
        assert ".strip().split(' ')" not in src, rel
        assert "file_path.split('/')[-1].split('.')[0] + '_image'" not in src, rel


def test_matplotlib_window_title_call_is_version_safe():
    src = _source(ROOT / "Detector" / "Ensemble" / "Test_Evaluation.ipynb")
    assert "fig.canvas.set_window_title" not in src


def test_imageset_files_are_not_appended():
    src = _source(ROOT / "Detector" / "YoloX" / "1_CreateFoldersDatasetYoloX.ipynb")
    assert "ImageSets/Main/' + conj[i] + '.txt', \"a\")" not in src


def test_demo_closes_the_label_file():
    src = (ROOT / "Detector" / "YoloX" / "demo.py").read_text(encoding="utf8")
    assert "file.close()" in src
