import torch

from fusion.protocol import DetectionCache, Frame, PostProcess
from fusion.tta import VIEWS, flip_image, fuse_views, unflip_boxes, view_agreement


def _frame(boxes: torch.Tensor, scores: torch.Tensor, labels: torch.Tensor) -> Frame:
    return Frame("seq_000001", "seq", "clear", (64, 48), boxes, scores, labels, boxes.clone(), labels.clone())


def test_unflip_inverts_the_flip_for_every_view() -> None:
    image = torch.zeros(3, 48, 64)
    image[:, 10:20, 5:15] = 1.0  # a box at x 5..15, y 10..20
    box = torch.tensor([[5.0, 10.0, 15.0, 20.0]])
    for view in VIEWS:
        flipped = flip_image(image, view)
        ys, xs = torch.nonzero(flipped[0], as_tuple=True)
        seen = torch.tensor([[xs.min(), ys.min(), xs.max() + 1, ys.max() + 1]], dtype=torch.float32)
        assert torch.allclose(unflip_boxes(seen, view, 64, 48), box), view


def test_identical_views_agree_completely() -> None:
    boxes = torch.tensor([[0.0, 0.0, 10.0, 10.0], [20.0, 20.0, 30.0, 34.0]])
    scores = torch.tensor([0.9, 0.4])
    labels = torch.tensor([1, 2])
    features = view_agreement(boxes, labels, [(boxes, scores, labels)] * 3)
    assert torch.allclose(features[:, 0:6:2], torch.ones(2, 3))
    assert torch.allclose(features[:, 1:6:2], scores[:, None].expand(2, 3))
    assert torch.allclose(features[:, -3], torch.full((2,), 3.0))
    assert torch.allclose(features[:, -2:], torch.zeros(2, 2))


def test_a_view_that_sees_nothing_is_silent() -> None:
    boxes = torch.tensor([[0.0, 0.0, 10.0, 10.0]])
    labels = torch.tensor([1])
    empty = (torch.zeros(0, 4), torch.zeros(0), torch.zeros(0, dtype=torch.int64))
    features = view_agreement(boxes, labels, [empty])
    assert torch.equal(features, torch.zeros(1, 6))


def test_fusing_identical_views_returns_the_same_detections() -> None:
    boxes = torch.tensor([[0.0, 0.0, 10.0, 10.0], [20.0, 20.0, 30.0, 34.0]])
    scores = torch.tensor([0.9, 0.4])
    labels = torch.tensor([1, 2])
    cache = DetectionCache("radar_bev", "test", ("car", "van", "truck", "bus"), [_frame(boxes, scores, labels)])
    fused = fuse_views([cache, cache, cache, cache], PostProcess(0.001, 0.5, 300), 0.55).frames[0]
    assert torch.allclose(fused.pred_boxes, boxes)
    assert torch.allclose(fused.pred_scores, scores)
    assert torch.equal(fused.pred_labels, labels)


def test_a_box_one_view_found_is_discounted() -> None:
    boxes = torch.tensor([[0.0, 0.0, 10.0, 10.0]])
    labels = torch.tensor([1])
    seen = DetectionCache("radar_bev", "test", ("car",), [_frame(boxes, torch.tensor([0.8]), labels)])
    unseen = DetectionCache(
        "radar_bev", "test", ("car",),
        [_frame(torch.zeros(0, 4), torch.zeros(0), torch.zeros(0, dtype=torch.int64))],
    )
    fused = fuse_views([seen, unseen], PostProcess(0.001, 0.5, 300), 0.55).frames[0]
    assert torch.allclose(fused.pred_scores, torch.tensor([0.4]))
