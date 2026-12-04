import numpy as np

from tracking.evaluation import load_tracks
from tracking.mot_format import MOTWriter


def test_writer_round_trips_through_load_tracks(tmp_path):
    path = tmp_path / "out" / "seq.txt"
    writer = MOTWriter(path)
    writer.add(1, np.array([3, 4]), np.array([[1.0, 2.0, 3.0, 4.0], [5.5, 6.5, 7.5, 8.5]]), np.array([0.9, 0.25]))
    writer.add(2, np.array([3]), np.array([[1.5, 2.0, 3.0, 4.0]]), np.array([0.8]))
    writer.close()

    rows = load_tracks(path)
    assert rows.shape == (3, 10)
    assert rows[:, :2].tolist() == [[1, 3], [1, 4], [2, 3]]
    np.testing.assert_allclose(rows[1, 2:7], [5.5, 6.5, 7.5, 8.5, 0.25])
    assert (rows[:, 7:] == -1).all()


def test_writer_without_boxes_writes_an_empty_file(tmp_path):
    writer = MOTWriter(tmp_path / "seq.txt")
    writer.close()
    assert (tmp_path / "seq.txt").read_text() == ""
