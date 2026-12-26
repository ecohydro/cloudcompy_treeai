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


def test_stem_clustering_requires_stem_points():
    points = np.zeros((50, 3))
    with pytest.raises(ValueError, match=r"stem_cls > 1"):
        treeaibox.stem_clustering(points, np.ones(50), points[:1],
                                 progress_callback=lambda _: None)


def test_las_load_raises_if_classification_cannot_be_read(tmp_path, monkeypatch):
    import laspy

    path = tmp_path / "broken_field.las"
    treeaibox.save_point_cloud(path, np.zeros((2, 3)))
    get_dimension = laspy.LasData.__getitem__

    def read_dimension(las, name):
        if name == "classification":
            raise ValueError("unreadable field")
        return get_dimension(las, name)

    monkeypatch.setattr(laspy.LasData, "__getitem__", read_dimension)
    with pytest.raises(ValueError, match=r"Cannot read LAS dimension 'classification'.*broken_field.las"):
        treeaibox.load_point_cloud(path)


def test_las_save_raises_if_existing_classification_is_invalid(tmp_path):
    path = tmp_path / "invalid_field.las"
    with pytest.raises(OverflowError, match="greater than allowed"):
        treeaibox.save_point_cloud(path, np.zeros((2, 3)), {"classification": [0, 100]})
    assert not path.exists()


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
    result, flagged_ids = treeaibox.tree_statistics(
        points, ids, treefilter=labels, output_path=output, progress_callback=progress.append,
    )

    assert flagged_ids == []
    centroid = np.mean(points[ids == 4, :2], axis=0)
    np.testing.assert_allclose(result, [[4, *centroid, 12, 9, 1]])
    np.testing.assert_allclose(result, np.loadtxt(output, skiprows=1, ndmin=2), atol=0.0005)
    assert progress[-1] == 100
    from_list, flagged_ids = treeaibox.tree_statistics(
        points, ids, treefilter=labels.tolist(), progress_callback=lambda _: None,
    )
    np.testing.assert_array_equal(from_list, result)
    assert flagged_ids == []


def test_tree_statistics_ground_only_returns_empty_array(plot_cloud):
    points, ids, labels = plot_cloud
    ground = labels == 1
    result, flagged_ids = treeaibox.tree_statistics(
        points[ground], ids[ground], treefilter=labels[ground], progress_callback=lambda _: None,
    )
    assert result.shape == (0, 6)
    assert flagged_ids == []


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


@pytest.mark.parametrize("collinear", [False, True], ids=["sparse", "collinear"])
def test_tree_statistics_flags_unmeasurable_crown(plot_cloud, tmp_path, collinear):
    points, ids, labels = plot_cloud
    fragment = points[ids == 4].copy()
    if collinear:
        fragment[:, 0] = 0.5
    else:
        fragment = fragment[:-1]

    # One valid crown, one fragment, and one unassigned vegetation point.
    points = np.vstack((points, fragment, [0.4, 0.4, 5.0]))
    ids = np.concatenate((ids, np.full(len(fragment), 7), [0]))
    labels = np.concatenate((labels, np.full(len(fragment) + 1, 2)))
    output = tmp_path / "stats.txt"
    stats, flagged_ids = treeaibox.tree_statistics(
        points, ids, treefilter=labels, output_path=output, progress_callback=lambda _: None,
    )

    np.testing.assert_array_equal(stats[:, 0], [4, 7])
    assert flagged_ids == [7]
    assert stats[0, 5] == pytest.approx(1)
    assert np.isfinite(stats[1, :5]).all()
    assert np.isnan(stats[1, 5])
    np.testing.assert_allclose(stats, np.loadtxt(output, skiprows=1), atol=0.0005)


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


def test_qsm_radius_flags_sparse_node(monkeypatch, stem_segment):
    from modules.qsm import applyQSM

    monkeypatch.setattr(applyQSM, "HAS_CIRCLE_FIT", True)
    points, tree, centroids = stem_segment
    radii, methods = applyQSM.calculateRadius(points[:5], tree, centroids)
    np.testing.assert_allclose(radii, [[[0, 0, 0, 0.04], [0, 0, 1, 0.04]]])
    assert methods == [["placeholder", "placeholder"]]


def test_qsm_radius_rejects_single_node_path(monkeypatch, stem_segment):
    from modules.qsm import applyQSM

    monkeypatch.setattr(applyQSM, "HAS_CIRCLE_FIT", True)
    points, _, centroids = stem_segment
    with pytest.raises(ValueError, match="path with fewer than two nodes"):
        applyQSM.calculateRadius(points, [[0]], centroids)


def test_qsm_radius_uses_median_for_unreliable_fit(monkeypatch, stem_segment):
    from modules.qsm import applyQSM

    monkeypatch.setattr(applyQSM, "HAS_CIRCLE_FIT", True)
    monkeypatch.setattr(applyQSM, "riemannSWFLa", lambda _: (0, 0, 0.5, 0.25), raising=False)
    radii, methods = applyQSM.calculateRadius(*stem_segment)
    np.testing.assert_allclose(radii, [[[0, 0, 0, 1], [0, 0, 1, 1]]])
    assert methods == [["median", "median"]]


def test_qsm_radius_returns_fitted_value(stem_segment):
    pytest.importorskip("circle_fit", reason="Optional QSM circle-fit dependency is unavailable")
    from modules.qsm import applyQSM

    radii, methods = applyQSM.calculateRadius(*stem_segment)
    np.testing.assert_allclose(radii, [[[0, 0, 0, 1], [0, 0, 1, 1]]])
    assert methods == [["fit", "fit"]]


def test_apply_qsm_writes_outputs_for_sparse_one_sided_branch(tmp_path):
    pytest.importorskip("circle_fit", reason="Optional QSM circle-fit dependency is unavailable")
    rng = np.random.default_rng(0)
    angles = np.linspace(0, 2 * np.pi, 14, endpoint=False)
    stem = [
        np.column_stack((
            0.047 * np.cos(angles),
            0.047 * np.sin(angles),
            0.022 * node + rng.normal(0, 0.001, angles.size),
            np.ones(angles.size),
            np.full(angles.size, node),
        ))
        for node in range(14)
    ]

    # Partial cross-sections with variable return density and an isolated fragment.
    branch = []
    for i, (x, count) in enumerate(((0.068, 12), (0.100, 4), (0.132, 15), (0.6, 7))):
        angles = np.linspace(-1.2, 1.2, count)
        distance = rng.uniform(0.001, 0.025, count)
        branch.append(np.column_stack((
            x + rng.normal(0, 0.003, count),
            distance * np.sin(angles),
            0.129 + 0.03 * i + distance * np.cos(angles),
            np.zeros(count),
            np.full(count, 14 + i),
        )))

    tree, _, _, radii, methods = treeaibox.apply_qsm(
        np.vstack(stem + branch), k_neighbors=12, max_connectivity_search_distance=0.052,
        output_dir=tmp_path, progress_callback=lambda _: None,
    )

    assert (tmp_path / "tree_structure.xml").stat().st_size > 0
    assert (tmp_path / "tree_mesh.obj").stat().st_size > 0
    assert {method for path in methods for method in path} == {"fit", "median", "placeholder"}
    for path, path_radii, path_methods in zip(tree, radii, methods, strict=True):
        assert len(path) == len(path_radii) == len(path_methods)
        for node, radius, method in zip(path, np.asarray(path_radii)[:, 3], path_methods):
            assert np.isfinite(radius) and radius > 0
            if node == 15:
                assert method == "placeholder"
                assert radius == pytest.approx(0.04)
            if node == 16:
                assert method == "median"


def test_qsm_flags_follow_smoothed_radius():
    from scipy.signal import medfilt

    from modules.qsm import applyQSM

    # Node 1 is a placeholder; the zero-padded median filter copies its value to node 0.
    radii = np.array([0.10, 0.04, 0.10, 0.10])
    methods = ["fit", "placeholder", "fit", "fit"]
    filtered = medfilt(radii, kernel_size=3)
    np.testing.assert_allclose(filtered, [0.04, 0.10, 0.10, 0.10])
    assert applyQSM._smoothed_methods(radii, filtered, methods) == [
        "placeholder", "fit", "fit", "fit"]
    # Equal values from different methods take the less certain one.
    assert applyQSM._smoothed_methods(
        np.array([0.1, 0.1, 0.1]), np.array([0.1, 0.1, 0.1]), ["fit", "median", "fit"]
    ) == ["median", "median", "median"]


def test_qsm_update_distance_handles_all_stem_connections():
    from modules.qsm import applyQSM

    rows = np.array([0, 1])
    cols = np.array([1, 0])
    distances = np.array([0.1, 0.1])
    graph = applyQSM.updatePointwiseClusterDistance(
        rows, cols, distances, {(0, 1)}, np.array([1, 1]))
    assert graph.nnz == 0
