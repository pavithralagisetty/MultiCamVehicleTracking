from collections import Counter

import pytest
import torch

from mcvt.data.veri import load_split, parse_name, relabel
from mcvt.reid.losses import batch_hard_triplet
from mcvt.reid.model import ReIDNet
from mcvt.reid.sampler import PKSampler


def test_parse_name():
    assert parse_name("0001_c001_00016450_0.jpg") == (1, 1)
    assert parse_name("0776_c020_00012345_1.jpg") == (776, 20)


def test_load_split_strips_crlf(tmp_path):
    (tmp_path / "image_query").mkdir()
    names = ["0002_c002_00030600_0.jpg", "0003_c004_00001_0.jpg"]
    for n in names:
        (tmp_path / "image_query" / n).write_bytes(b"")
    (tmp_path / "name_query.txt").write_bytes(("\r\n".join(names) + "\r\n").encode())
    items = load_split(tmp_path, "query")
    assert [(it.vid, it.cam) for it in items] == [(2, 2), (3, 4)]
    assert relabel(items) == {2: 0, 3: 1}


def test_load_split_missing_image(tmp_path):
    (tmp_path / "image_test").mkdir()
    (tmp_path / "name_test.txt").write_text("0002_c002_00030600_0.jpg\n")
    with pytest.raises(FileNotFoundError):
        load_split(tmp_path, "test")


def test_pk_sampler_batches():
    labels = [0] * 10 + [1] * 2 + [2] * 6 + [3] * 5  # id 1 has fewer than K images
    s = PKSampler(labels, p=2, k=4, seed=0)
    batches = list(s)
    assert len(batches) == len(s) == 2
    seen = set()
    for b in batches:
        counts = Counter(labels[i] for i in b)
        assert len(b) == 8 and len(counts) == 2 and set(counts.values()) == {4}
        seen |= set(counts)
    assert seen == {0, 1, 2, 3}  # every identity once per epoch


def test_pk_sampler_needs_p_ids():
    with pytest.raises(ValueError):
        PKSampler([0, 0, 1], p=3, k=2)


def test_batch_hard_triplet_picks_hardest():
    emb = torch.tensor([[0.0, 0.0], [1.0, 0.0], [5.0, 0.0], [5.0, 2.0]])
    labels = torch.tensor([0, 0, 1, 1])
    # anchor 0: hardest pos 1.0, hardest neg 5.0 -> 0; anchor 1: pos 1, neg 4 -> 0
    # anchor 2: pos 2, neg 4 -> 0; anchor 3: pos 2, neg sqrt(16+4)=4.47 -> 0
    assert batch_hard_triplet(emb, labels, margin=0.3).item() == pytest.approx(0.0)
    # with a big margin each anchor gives pos - neg + margin
    expected = ((1 - 5 + 5) + (1 - 4 + 5) + (2 - 4 + 5) + (2 - 20 ** 0.5 + 5)) / 4
    assert batch_hard_triplet(emb, labels, margin=5.0).item() == pytest.approx(expected, rel=1e-5)


def test_model_shapes():
    m = ReIDNet(num_classes=7, dim=32, pretrained=False)
    x = torch.randn(4, 3, 64, 64)
    emb, logits = m(x)
    assert emb.shape == (4, 32) and logits.shape == (4, 7)
    m.eval()
    with torch.no_grad():
        f = m(x)
    assert f.shape == (4, 32)
    assert torch.allclose(f.norm(dim=1), torch.ones(4), atol=1e-5)


def test_map_cmc_by_hand():
    import numpy as np
    from mcvt.reid.evaluate import map_cmc

    q = np.array([[1.0, 0.0]])
    # gallery sorted by similarity to q: g0 (same id, same cam -> ignored), g1 (other id), g2 (same id), g3 (same id)
    g = np.array([[1.0, 0.0], [0.9, 0.1], [0.8, 0.2], [0.0, 1.0]])
    g = g / np.linalg.norm(g, axis=1, keepdims=True)
    m = map_cmc(q, np.array([5]), np.array([1]), g, np.array([5, 7, 5, 5]), np.array([1, 2, 3, 4]), ranks=(1, 2))
    assert m["rank1"] == 0.0 and m["rank2"] == 1.0
    assert m["mAP"] == pytest.approx((1 / 2 + 2 / 3) / 2)


def test_map_cmc_skips_query_without_match():
    import numpy as np
    from mcvt.reid.evaluate import map_cmc

    q = np.array([[1.0, 0.0], [0.0, 1.0]])
    g = np.array([[1.0, 0.0], [0.0, 1.0]])
    m = map_cmc(q, np.array([1, 2]), np.array([1, 1]), g, np.array([1, 2]), np.array([2, 1]), ranks=(1,))
    assert m["num_queries"] == 1 and m["rank1"] == 1.0 and m["mAP"] == 1.0
