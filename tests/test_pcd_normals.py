"""Pixel-grid surface normal estimation for PixelPoints and RGBDImage."""
import numpy as np
import pytest

o3d = pytest.importorskip("open3d")
pytest.importorskip("pytorch3d")


def _pinhole_points(H: int, W: int, depth: np.ndarray, fx: float = 500.0, fy: float = 500.0) -> np.ndarray:
    cx, cy = (W - 1) / 2.0, (H - 1) / 2.0
    uu, vv = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))
    return np.stack([(uu - cx) * depth / fx, (vv - cy) * depth / fy, depth], axis=-1)


def test_pixel_points_normals_planar_surface_and_invalid_mask():
    from reconstruction.primitive.pcd import PixelPoints

    H, W = 64, 80
    depth = np.full((H, W), 2.0, dtype=np.float32)
    pts_cam = _pinhole_points(H, W, depth)

    # Rotate camera 90 degrees around Y (camera +Z maps to world +X, so camera-facing normal is world -X)
    c2w = np.eye(4, dtype=np.float32)
    c2w[:3, :3] = np.array([[0, 0, 1], [0, 1, 0], [-1, 0, 0]], dtype=np.float32)
    c2w[:3, 3] = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    pts_world = (pts_cam @ c2w[:3, :3].T) + c2w[:3, 3]

    valid = np.zeros((H, W), dtype=bool)
    valid[10:54, 15:65] = True
    pts_world[~valid] = np.nan

    pcd = PixelPoints(pts_world, pixel_valid=valid, extrinsics_c2w=c2w)
    normals = pcd.normals

    assert normals.shape == (H, W, 3)
    assert normals.dtype == np.float32
    np.testing.assert_allclose(normals[~valid], -1.0)
    norms = np.linalg.norm(normals[valid], axis=-1)
    np.testing.assert_allclose(norms, 1.0, atol=1e-5)
    expected = np.array([-1.0, 0.0, 0.0], dtype=np.float32)
    np.testing.assert_allclose(normals[valid], np.broadcast_to(expected, (valid.sum(), 3)), atol=1e-3)


def test_pixel_points_normals_respect_depth_discontinuity():
    from reconstruction.primitive.pcd import PixelPoints

    H, W = 64, 80
    depth = np.full((H, W), 1.5, dtype=np.float32)
    depth[:, W // 2:] = 3.0  # sharp 1.5 m jump down the middle
    pts = _pinhole_points(H, W, depth)
    valid = np.ones((H, W), dtype=bool)

    pcd = PixelPoints(pts, pixel_valid=valid, extrinsics_c2w=np.eye(4, dtype=np.float32))
    normals = pcd.normals

    expected = np.broadcast_to(np.array([0.0, 0.0, -1.0], dtype=np.float32), (H - 10, 3))
    # Even right next to the discontinuity, normals should remain perpendicular to each plane
    np.testing.assert_allclose(normals[5:-5, W // 2 - 2], expected, atol=1e-3)
    np.testing.assert_allclose(normals[5:-5, W // 2 + 2], expected, atol=1e-3)


def test_pixel_points_normals_features_override_and_edge_cases(monkeypatch):
    import torch
    from reconstruction.primitive.pcd import PixelPoints

    # Precomputed normals in features are returned directly with zero normals mapped to -1
    feat_normals = np.array([[[0.0, 0.0, 0.0], [0.0, 1.0, 0.0]]], dtype=np.float32)
    pcd_feat = PixelPoints(np.zeros((1, 2, 3), dtype=np.float32), pixel_features={'normals': feat_normals.copy()})
    np.testing.assert_allclose(pcd_feat.normals[0, 0], [-1.0, -1.0, -1.0])
    np.testing.assert_allclose(pcd_feat.normals[0, 1], [0.0, 1.0, 0.0])

    # All-invalid or degenerate grids return -1.0 cleanly
    pcd_empty = PixelPoints(np.zeros((16, 16, 3), dtype=np.float32), pixel_valid=np.zeros((16, 16), dtype=bool))
    np.testing.assert_allclose(pcd_empty.normals, -1.0)
    pcd_tiny = PixelPoints(np.zeros((1, 8, 3), dtype=np.float32), pixel_valid=np.ones((1, 8), dtype=bool))
    np.testing.assert_allclose(pcd_tiny.normals, -1.0)

    # CPU fallback and extrinsics_c2w=None (e.g., from_partials)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    pts1 = _pinhole_points(24, 32, np.full((24, 32), 2.0, dtype=np.float32))
    pts2 = _pinhole_points(24, 32, np.full((24, 32), 2.0, dtype=np.float32)) + np.array([2.0, 0.0, 0.0], dtype=np.float32)
    stitched = PixelPoints.from_partials(PixelPoints(pts1), PixelPoints(pts2))
    assert stitched.extrinsics_c2w is None
    stitched_normals = stitched.normals
    assert stitched_normals.shape == (24, 64, 3)
    expected = np.broadcast_to(np.array([0.0, 0.0, -1.0], dtype=np.float32), (16, 24, 3))
    np.testing.assert_allclose(stitched_normals[4:-4, 4:28], expected, atol=1e-3)
    np.testing.assert_allclose(stitched_normals[4:-4, 36:60], expected, atol=1e-3)


def test_rgbd_normals_rotation_and_visualize_features():
    from reconstruction.primitive.pcd import RGBDImage

    H, W = 32, 40
    K = np.array([[500.0, 0.0, (W - 1) / 2.0], [0.0, 500.0, (H - 1) / 2.0], [0.0, 0.0, 1.0]], dtype=np.float32)
    w2c = np.eye(4, dtype=np.float32)
    rgb = np.zeros((H, W, 3), dtype=np.uint8)
    mask = np.ones((H, W), dtype=bool)
    depth = np.full((H, W), 2.0, dtype=np.float32)
    depth[0, 0] = 2.5  # Open3D truncates depth >= self.depth.max()

    rgbd = RGBDImage(rgb=rgb, mask=mask, depth=depth, intrinsic=K, extrinsic_w2c=w2c)
    for rot in (None, '90_CLOCKWISE', '90_COUNTERCLOCKWISE', '180'):
        rotated = rgbd.rotate(rot)
        normals = rotated.normals
        assert normals.shape == (*rotated.image_size_hw, 3)
        expected = np.broadcast_to(np.array([0.0, 0.0, -1.0], dtype=np.float32), rotated.image_size_hw + (3,))
        # Exclude the corner pixel (depth=2.5) and its immediate border
        np.testing.assert_allclose(normals[2:-2, 2:-2], expected[2:-2, 2:-2], atol=1e-3)

    vis_bgr = rgbd.visualize_features('normals')
    assert vis_bgr.shape == (H, W, 3)
    assert vis_bgr.dtype == np.uint8
    # World normal (0, 0, -1) -> RGB (128, 128, 0) -> BGR (0, 128, 128)
    np.testing.assert_allclose(vis_bgr[H // 2, W // 2], [0, 128, 128], atol=1)

    png = rgbd.save_png(out_path=None)
    assert png.shape == (H, W * 4, 3)
    assert png.dtype == np.uint8

    # Precomputed normals in features skip unproject and render directly
    pre_normals = np.zeros((H, W, 3), dtype=np.float32)
    pre_normals[..., 1] = 1.0
    rgbd_pre = RGBDImage(rgb=rgb, mask=mask, depth=None, intrinsic=K, extrinsic_w2c=w2c, features={'normals': pre_normals})
    vis_pre = rgbd_pre.visualize_features('normals')
    np.testing.assert_allclose(vis_pre[H // 2, W // 2], [128, 255, 128], atol=1)


def test_radius_inliers_drop_isolated_points_and_keep_surfaces():
    from reconstruction.primitive.pcd import PixelPoints
    H, W = 64, 64
    yy, xx = np.meshgrid(np.arange(H), np.arange(W), indexing='ij')
    points = np.stack([xx * 0.002, yy * 0.002, np.full((H, W), 1.0)], axis=-1)  # (H, W, 3), a 2 mm grid plane
    points[10, 10, 2] = 1.5
    points[40, 50, 2] = 0.6
    valid = np.ones((H, W), dtype=bool)
    keep = PixelPoints.radius_inliers(points, valid, nb_points=30, radius=0.03)
    assert not keep[10, 10] and not keep[40, 50]
    assert keep[20:44, 20:44].all()


def test_spill_free_mask_drops_background_on_the_edge_and_keeps_closer_parts():
    from reconstruction.primitive.pcd import RGBDImage
    H, W = 120, 120
    mask = np.zeros((H, W), dtype=bool)
    mask[20:100, 20:100] = True
    depth = np.full((H, W), 3.0, dtype=np.float32)
    depth[mask] = 1.0
    depth[20:100, 20:23] = 3.0
    depth[50:60, 50:60] = 0.7
    K = np.array([[100.0, 0, W / 2], [0, 100.0, H / 2], [0, 0, 1]])
    rgbd = RGBDImage(rgb=np.zeros((H, W, 3), np.uint8), mask=mask, depth=depth, intrinsic=K, extrinsic_w2c=np.eye(4))
    keep = rgbd.spill_free_mask(band_px=10, depth_margin=0.15)
    assert not keep[20:100, 20:23][10:-10].any()
    assert keep[50:60, 50:60].all()
    assert keep[30:90, 40:90].all()
