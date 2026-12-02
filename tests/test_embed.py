import cv2
import numpy as np
import pytest
import torch

from mcvt.eval.single_cam import track_gt_ids
from mcvt.reid.embed import (embed_tracks, evenly_spaced, load_embeddings, mean_embeddings,
                             save_embeddings, select_crops, usable_box)


def box(tid, frame, x, y, w, h):
    return {"track_id": tid, "frame": frame, "x": x, "y": y, "w": w, "h": h}


def test_usable_box():
    assert usable_box(box(1, 1, 100, 100, 50, 40), 640, 480, 32, 5)
    assert not usable_box(box(1, 1, 100, 100, 50, 20), 640, 480, 32, 5)  # too small
    assert not usable_box(box(1, 1, 2, 100, 50, 40), 640, 480, 32, 5)  # touches left edge
    assert not usable_box(box(1, 1, 600, 100, 39, 40), 640, 480, 32, 5)  # touches right edge


def test_evenly_spaced():
    assert evenly_spaced([1, 2, 3], 10) == [1, 2, 3]
    assert evenly_spaced(list(range(10)), 3) == [0, 4, 9]
    assert len(evenly_spaced(list(range(100)), 10)) == 10


def test_select_crops_skips_bad_boxes_and_falls_back():
    rows = [box(1, f, 100, 100, 50, 50) for f in range(1, 21)]
    rows += [box(1, 21, 0, 100, 50, 50)]  # cut off, skipped
    rows += [box(2, 1, 100, 100, 10, 10), box(2, 2, 100, 100, 20, 20)]  # all tiny
    chosen, fallback = select_crops(rows, 5, 640, 480, 32, 5)
    assert len(chosen[1]) == 5 and all(r["x"] > 0 for r in chosen[1])
    assert [r["frame"] for r in chosen[1]][0] == 1 and chosen[1][-1]["frame"] == 20
    assert fallback == {2} and len(chosen[2]) == 2


def test_mean_embeddings_normalized():
    tids, emb = mean_embeddings({5: np.array([3.0, 4.0]), 2: np.array([0.0, 2.0])})
    assert list(tids) == [2, 5]
    np.testing.assert_allclose(emb, [[0, 1], [0.6, 0.8]], atol=1e-6)


class MeanColor(torch.nn.Module):
    """Stand-in re-ID model: the per-channel mean, normalized."""

    def forward(self, x):
        return torch.nn.functional.normalize(x.mean(dim=(2, 3)), dim=1)


def test_embed_tracks_on_tiny_video(tmp_path):
    path = tmp_path / "v.avi"
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10, (320, 240))
    for _ in range(6):
        img = np.zeros((240, 320, 3), np.uint8)
        img[50:150, 20:120] = (0, 0, 255)  # red car (BGR)
        img[50:150, 180:280] = (255, 0, 0)  # blue car
        vw.write(img)
    vw.release()
    rows = [box(1, f, 30, 60, 80, 80) for f in range(1, 7)] + [box(2, f, 190, 60, 80, 80) for f in range(2, 5)]
    import torchvision.transforms as T
    out = embed_tracks(path, rows, MeanColor(), T.Compose([T.Resize((32, 32)), T.ToTensor()]),
                       torch.device("cpu"), {"n_crops": 4, "min_box_side": 32, "edge_margin_px": 5, "batch_size": 3})
    assert list(out["track_ids"]) == [1, 2] and list(out["n_crops"]) == [4, 3]
    red, blue = out["emb"]
    assert red[0] > 0.9 and blue[2] > 0.9  # RGB order: crops were converted from BGR

    save_embeddings(tmp_path / "e.npz", out)
    d = load_embeddings(tmp_path / "e.npz")
    np.testing.assert_allclose(d[2], blue)


def test_track_gt_ids():
    gt = np.array([[1, 7, 10, 10, 50, 50], [2, 7, 12, 10, 50, 50], [1, 8, 200, 200, 40, 40]], float)
    rows = [box(1, 1, 11, 10, 50, 50), box(1, 2, 12, 11, 50, 50), box(1, 3, 12, 11, 50, 50),
            box(2, 1, 400, 400, 30, 30)]
    assert track_gt_ids(gt, rows) == {1: 7, 2: -1}
