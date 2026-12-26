"""Experiment G: the cross-dataset analysis and the Tiny-ImageNet config."""
import os
import shutil
import subprocess
import sys

import numpy as np
import pandas as pd
import yaml

ROOT = os.path.join(os.path.dirname(__file__), "..")
RES = os.path.join(ROOT, "results")


def _perturbed_copy(dst, seed=1):
    """Second 'dataset' made from the pilot results with a little noise on the geometry, so the test needs no download."""
    shutil.copytree(RES, dst)
    g = pd.read_csv(os.path.join(dst, "geometry.csv"))
    rng = np.random.default_rng(seed)
    g["qlid_median"] = g["qlid_median"] * (1 + 0.03 * rng.standard_normal(len(g)))
    g.to_csv(os.path.join(dst, "geometry.csv"), index=False)


def test_cross_dataset_runs_and_reproduces_paper_p1(tmp_path):
    d2 = str(tmp_path / "second")
    _perturbed_copy(d2)
    out = str(tmp_path / "out")
    r = subprocess.run([sys.executable, os.path.join(ROOT, "paper", "cross_dataset.py"),
                        f"Food-101={RES}", f"Second={d2}", "--out", out], capture_output=True, text=True, cwd=ROOT)
    assert r.returncode == 0, r.stderr
    for f in ("cross_dataset.csv", "cross_dataset.tex", "cross_dataset_summary.txt"):
        assert os.path.exists(os.path.join(out, f)), f
    tex = open(os.path.join(out, "cross_dataset.tex")).read()
    assert "tab:crossdata" in tex
    s = open(os.path.join(out, "cross_dataset_summary.txt")).read()
    assert "0.94" in s and "exact permutation" in s, s


def test_tinyimagenet_config_is_consistent():
    cfg = yaml.safe_load(open(os.path.join(ROOT, "configs", "colab_image2_tinyimagenet.yaml")))
    assert cfg["name"] == "colab_image2"
    base = yaml.safe_load(open(os.path.join(ROOT, "configs", "colab_survey.yaml")))
    assert [m if isinstance(m, str) else m.get("name") for m in cfg["models"]] == \
           [m if isinstance(m, str) else m.get("name") for m in base["models"]]


def test_two_real_workloads_reproduce_the_paper_numbers(tmp_path):
    """Food-101 (pilot) and FiQA (text run): the values that the survey reports in Section 11."""
    fiqa = os.path.join(ROOT, "results_text_fiqa")
    out = str(tmp_path / "out")
    r = subprocess.run([sys.executable, os.path.join(ROOT, "paper", "cross_dataset.py"),
                        f"Food-101={RES}", f"FiQA={fiqa}", "--out", out], capture_output=True, text=True, cwd=ROOT)
    assert r.returncode == 0, r.stderr
    t = pd.read_csv(os.path.join(out, "cross_dataset.csv")).set_index("dataset")
    assert abs(t.loc["Food-101", "p1_rho"] - 0.943) < 0.002 and abs(t.loc["Food-101", "p1_p"] - 0.0167) < 0.002
    assert abs(t.loc["FiQA", "p1_rho"] - 1.0) < 1e-9 and abs(t.loc["FiQA", "p1_p"] - 0.0028) < 0.001
    assert int(t.loc["Food-101", "p5_n_up"]) == 6 and int(t.loc["FiQA", "p5_n_up"]) == 6
    assert int(t.loc["Food-101", "p4_n_up"]) == 1 and int(t.loc["FiQA", "p4_n_up"]) == 5
    assert int(t.loc["Food-101", "p4_n_agree"] + t.loc["Food-101", "p5_n_agree"]) == 11
