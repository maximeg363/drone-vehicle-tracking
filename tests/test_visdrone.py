import numpy as np
import pytest

from tracking.visdrone import boxes_by_frame, list_sequences, load_annotations, vehicle_ground_truth


def write_split(root, name, frames, lines):
    seq = root / "sequences" / name
    seq.mkdir(parents=True)
    for i in range(1, frames + 1):
        (seq / f"{i:07d}.jpg").write_bytes(b"")
    (root / "annotations").mkdir(exist_ok=True)
    (root / "annotations" / f"{name}.txt").write_text("\n".join(lines) + "\n")


def test_list_sequences_finds_frames_and_annotations(tmp_path):
    write_split(tmp_path, "seq_b", 3, ["1,1,0,0,10,10,1,4,0,0"])
    write_split(tmp_path, "seq_a", 2, ["1,1,0,0,10,10,1,4,0,0"])
    (tmp_path / "sequences" / "seq_a" / "notes.txt").write_text("not a frame")

    seqs = list_sequences(tmp_path)

    assert [s.name for s in seqs] == ["seq_a", "seq_b"]
    assert seqs[0].num_frames == 2
    assert seqs[0].frame_paths[0].name == "0000001.jpg"
    assert seqs[1].annotation_path.name == "seq_b.txt"


def test_list_sequences_explains_a_wrong_root(tmp_path):
    with pytest.raises(FileNotFoundError, match="sequences"):
        list_sequences(tmp_path)


def test_load_annotations_handles_empty_files(tmp_path):
    path = tmp_path / "empty.txt"
    path.write_text("")
    assert load_annotations(path).shape == (0, 10)


def test_vehicle_ground_truth_keeps_scored_vehicles_only():
    ann = np.array([
        [1, 1, 0, 0, 5, 5, 1, 4, 0, 0],   # car, scored
        [1, 2, 0, 0, 5, 5, 0, 4, 0, 0],   # car, not scored
        [1, 3, 0, 0, 5, 5, 1, 1, 0, 0],   # pedestrian
        [1, 4, 0, 0, 5, 5, 1, 9, 0, 0],   # bus
        [1, 5, 0, 0, 5, 5, 1, 7, 0, 0],   # tricycle
    ])
    assert vehicle_ground_truth(ann)[:, 1].tolist() == [1, 4]


def test_boxes_by_frame_groups_rows():
    ann = np.array([[2, 1, 0, 0, 1, 1, 1, 4, 0, 0], [1, 2, 0, 0, 1, 1, 1, 4, 0, 0], [2, 3, 0, 0, 1, 1, 1, 4, 0, 0]])
    grouped = boxes_by_frame(ann)
    assert sorted(grouped) == [1, 2]
    assert grouped[2][:, 1].tolist() == [1, 3]
