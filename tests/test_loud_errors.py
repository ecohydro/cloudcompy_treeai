"""Regression tests using local data and no model downloads."""

from importlib import import_module

import numpy as np
import pytest

import treeaibox


CLASSIFICATION_ENTRY_POINTS = [
    ("tree_filtering", ("model",), "modules.filter.componentFilter", "filterPoints"),
    ("tree_location", ("model",), "modules.treeisonet.treeLoc", "treeLoc"),
    ("tree_offset", ([[0, 0, 0]], "model"), "modules.treeisonet.treeOff", "treeOff"),
    ("stem_clustering", ([2, 2], [[0, 0, 0]]), "modules.treeisonet.stemCluster", "shortestpath3D"),
    ("crown_clustering", ([1, 1],), "modules.treeisonet.crownCluster", "shortestpath3D"),
    ("crown_offset", ([1, 1], "model"), "modules.treeisonet.crownOff", "crownOff"),
]


@pytest.fixture
def las_cloud(tmp_path):
    path = tmp_path / "sample.las"
    treeaibox.save_point_cloud(path, np.array([[0., 0., 0.], [1., 1., 1.]]))
    return treeaibox.load_point_cloud(path)


@pytest.mark.parametrize("name,args,module,backend", CLASSIFICATION_ENTRY_POINTS)
def test_unclassified_las_runs_and_classified_las_raises(
    name, args, module, backend, las_cloud, monkeypatch,
):
    run = getattr(treeaibox, name)
    points, fields = las_cloud["points"], las_cloud["fields"]
    np.testing.assert_array_equal(fields["classification"], [0, 0])

    expected = np.array([1, 2])
    processing = import_module(module)
    monkeypatch.setattr(processing, backend, lambda *args, **kwargs: expected)
    monkeypatch.setattr(treeaibox, "get_config_path", lambda *args: "local.json")
    monkeypatch.setattr(treeaibox, "get_model_path", lambda *args, **kwargs: "local.pth")
    if name == "crown_clustering":
        monkeypatch.setattr(processing, "init_cutpursuit", lambda *args, **kwargs: (expected, 2))

    for classifications in ([0, 0], [0, 1], [1, 1]):
        fields["classification"][:] = classifications
        assert run(points, *args, fields=fields, progress_callback=lambda _: None) is expected

    fields["classification"][:] = [2, 5]
    with pytest.raises(treeaibox.AlreadyClassifiedError, match=rf"{name}:.*classification"):
        run(points, *args, fields=fields)

    assert run(points, *args, fields=fields, check_classified=False,
               progress_callback=lambda _: None) is expected


def test_treefilter_labels_are_distinct_from_las_classification(las_cloud):
    fields = {**las_cloud["fields"], "treefilter": np.ones(2)}
    with pytest.raises(treeaibox.AlreadyClassifiedError, match="treefilter"):
        treeaibox.tree_filtering(las_cloud["points"], "model", fields=fields)


def test_cloudcompy_classification_is_detected():
    pytest.importorskip("cloudComPy", reason="Optional CloudComPy bridge is unavailable")
    from treeaibox_io import cloudcompy_to_numpy, numpy_to_cloudcompy

    points = np.array([[0., 0., 0.], [1., 1., 1.]])
    cloud = numpy_to_cloudcompy(points, fields={"Classification": np.array([2, 5])})
    data = cloudcompy_to_numpy(cloud)
    with pytest.raises(treeaibox.AlreadyClassifiedError, match="Classification"):
        treeaibox.tree_filtering(data["points"], "model", fields=data["fields"])


@pytest.mark.parametrize(
    "name,args", [(name, args) for name, args, _, _ in CLASSIFICATION_ENTRY_POINTS if "model" in args],
)
@pytest.mark.parametrize("existing", [True, False], ids=["corrupt", "missing"])
def test_bad_model_config_raises(name, args, existing, monkeypatch, tmp_path):
    config_path = tmp_path / "model.json"
    if existing:
        config_path.write_text("{")
    monkeypatch.setattr(treeaibox, "get_config_path", lambda *args: config_path)
    monkeypatch.setattr(treeaibox, "get_model_path", lambda *args, **kwargs: "unused.pth")

    error = ValueError if existing else FileNotFoundError
    with pytest.raises(error, match=r"model\.json"):
        getattr(treeaibox, name)(np.zeros((2, 3)), *args, progress_callback=lambda _: None)


@pytest.fixture
def plot_cloud():
    ground = [[x, y, 2.] for x in (0., 1.1, 2.2) for y in (0., 1.1, 2.2)]
    crown = [[.2, .2, 4.], [1.2, .2, 5.], [1.2, 1.2, 6.], [.2, 1.2, 7.],
             [.5, .5, 8.], [.6, .6, 10.], [.7, .7, 12.]]
    points = np.array(ground + crown)
    ids = np.array([0] * len(ground) + [4] * len(crown))
    labels = np.where(ids == 0, 1, 2)
    return points, ids, labels


def test_tree_statistics_returns_grounded_measurements_and_writes_table(plot_cloud, tmp_path):
    points, ids, labels = plot_cloud
    output = tmp_path / "stats.txt"
    progress = []
    result = treeaibox.tree_statistics(
        points, ids, treefilter=labels, output_path=output, progress_callback=progress.append,
    )

    centroid = np.mean(points[ids == 4, :2], axis=0)
    np.testing.assert_allclose(result, [[4, *centroid, 12, 9, 1]])
    np.testing.assert_allclose(result, np.loadtxt(output, skiprows=1, ndmin=2), atol=0.0005)
    assert progress[-1] == 100
    np.testing.assert_array_equal(
        treeaibox.tree_statistics(points, ids, treefilter=labels.tolist(),
                                  progress_callback=lambda _: None),
        result,
    )


def test_tree_statistics_ground_only_returns_empty_array(plot_cloud):
    points, ids, labels = plot_cloud
    ground = labels == 1
    result = treeaibox.tree_statistics(points[ground], ids[ground], treefilter=labels[ground],
                                       progress_callback=lambda _: None)
    assert result.shape == (0, 6)


@pytest.mark.parametrize("labels,message", [
    (None, "require treefilter"),
    (np.full(16, 2), "no ground points"),
    ([1], "one finite classification label"),
])
def test_tree_statistics_rejects_missing_ground(plot_cloud, tmp_path, labels, message):
    points, ids, _ = plot_cloud
    output = tmp_path / "stats.txt"
    with pytest.raises(ValueError, match=message):
        treeaibox.tree_statistics(points, ids, treefilter=labels, output_path=output,
                                  progress_callback=lambda _: None)
    assert not output.exists()


def test_tree_statistics_rejects_unsupported_ground_geometry(plot_cloud, tmp_path):
    points, ids, labels = plot_cloud
    # Three ground cells on one grid line cannot support a 2-D cubic DTM.
    labels[points[:, 0] > 0] = 2
    output = tmp_path / "stats.txt"
    with pytest.raises(ValueError, match="do not support DTM interpolation"):
        treeaibox.tree_statistics(points, ids, treefilter=labels, output_path=output,
                                  progress_callback=lambda _: None)
    assert not output.exists()


def test_tree_statistics_rejects_unmeasurable_crown(plot_cloud, tmp_path):
    points, ids, labels = plot_cloud
    output = tmp_path / "stats.txt"
    with pytest.raises(ValueError, match="Tree 4 needs at least seven points for crown area"):
        treeaibox.tree_statistics(points[:-1], ids[:-1], treefilter=labels[:-1], output_path=output,
                                  progress_callback=lambda _: None)
    assert not output.exists()


def test_tree_statistics_rejects_degenerate_crown(plot_cloud, tmp_path):
    points, ids, labels = plot_cloud
    points[ids == 4, 0] = 0.5
    output = tmp_path / "stats.txt"
    with pytest.raises(ValueError, match="Tree 4 points do not enclose a crown area"):
        treeaibox.tree_statistics(points, ids, treefilter=labels, output_path=output,
                                  progress_callback=lambda _: None)
    assert not output.exists()


def test_crown_clustering_requires_cut_pursuit(monkeypatch):
    from modules.treeisonet import crownCluster

    monkeypatch.setattr(crownCluster, "HAS_CUT_PURSUIT", False)
    with pytest.raises(ImportError, match="Crown clustering requires cut_pursuit_py"):
        treeaibox.crown_clustering(np.zeros((2, 3)), np.ones(2), progress_callback=lambda _: None)


def test_qsm_segmentation_requires_cut_pursuit(monkeypatch):
    from modules.qsm import applyQSM

    monkeypatch.setattr(applyQSM, "HAS_CUT_PURSUIT", False)
    with pytest.raises(ImportError, match="QSM stem and branch segmentation requires cut_pursuit_py"):
        treeaibox.init_segmentation(np.zeros((2, 4)), progress_callback=lambda _: None)


@pytest.fixture
def stem_segment():
    angles = np.linspace(0, 2 * np.pi, 8, endpoint=False)
    ring = np.column_stack((np.cos(angles), np.sin(angles), np.ones(8), np.ones(8)))
    points = np.vstack(([0., 0., 0., 0.], ring))
    return points, [[0, 1]], np.array([[0., 0., 0.], [0., 0., 1.]])


def test_qsm_radius_requires_circle_fit(monkeypatch, stem_segment):
    from modules.qsm import applyQSM

    monkeypatch.setattr(applyQSM, "HAS_CIRCLE_FIT", False)
    with pytest.raises(ImportError, match="QSM radius fitting requires circle-fit"):
        applyQSM.calculateRadius(*stem_segment)


def test_qsm_radius_rejects_sparse_node(monkeypatch, stem_segment):
    from modules.qsm import applyQSM

    monkeypatch.setattr(applyQSM, "HAS_CIRCLE_FIT", True)
    points, tree, centroids = stem_segment
    with pytest.raises(ValueError, match="node 1: at least five points are required"):
        applyQSM.calculateRadius(points[:5], tree, centroids)


def test_qsm_radius_rejects_single_node_path(monkeypatch, stem_segment):
    from modules.qsm import applyQSM

    monkeypatch.setattr(applyQSM, "HAS_CIRCLE_FIT", True)
    points, _, centroids = stem_segment
    with pytest.raises(ValueError, match="path with fewer than two nodes"):
        applyQSM.calculateRadius(points, [[0]], centroids)


def test_qsm_radius_rejects_unreliable_fit(monkeypatch, stem_segment):
    from modules.qsm import applyQSM

    monkeypatch.setattr(applyQSM, "HAS_CIRCLE_FIT", True)
    monkeypatch.setattr(applyQSM, "riemannSWFLa", lambda _: (0, 0, 1, 0.5), raising=False)
    with pytest.raises(ValueError, match="node 1: circle fit is unreliable"):
        applyQSM.calculateRadius(*stem_segment)


def test_qsm_radius_returns_fitted_value(stem_segment):
    pytest.importorskip("circle_fit", reason="Optional QSM circle-fit dependency is unavailable")
    from modules.qsm import applyQSM

    radii = applyQSM.calculateRadius(*stem_segment)
    np.testing.assert_allclose(radii, [[[0, 0, 0, 1], [0, 0, 1, 1]]])
