from __future__ import annotations

from typing import Sequence, Optional, Literal, Tuple, List

import cv2
import numpy as np
import open3d as o3d
import torch
import torch.nn.functional as F

from reconstruction.primitive.pcd import RGBDImage

MIN_STATIC_WEIGHT: float = 1e-3
MIN_FRAGMENT_WEIGHT: float = 1e-4

DEFAULT_EDGE_WIDTH_PX: int = 8
DEFAULT_EDGE_STEP_RATIO: float = 0.025
DEFAULT_NOISE_REFERENCE_M: float = 1.0
DEFAULT_GRAZING_FLOOR: float = 0.1
DEFAULT_ANGULAR_EXPONENT: float = 4.0
DEFAULT_DEPTH_TOLERANCE_M: float = 0.015
DEFAULT_DEPTH_TOLERANCE_RATIO: float = 0.01
DEFAULT_KERNEL_SHARPNESS: float = 2.0
DEFAULT_SPLAT_RADIUS: float = 1.5


def srgb_to_linear(c: torch.Tensor) -> torch.Tensor:
    """
    Convert sRGB values to linear light (IEC 61966-2-1).

    Parameters
    ----------
    c : torch.Tensor
        sRGB values in [0, 1].

    Returns
    -------
    torch.Tensor
        Linear values, same shape as ``c``.
    """
    return torch.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(c: torch.Tensor) -> torch.Tensor:
    """
    Convert linear-light values to sRGB (IEC 61966-2-1). Inputs are clamped to [0, 1] first.

    Parameters
    ----------
    c : torch.Tensor
        Linear values.

    Returns
    -------
    torch.Tensor
        sRGB values in [0, 1], same shape as ``c``.
    """
    c = torch.clamp(c, 0.0, 1.0)
    return torch.where(c <= 0.0031308, c * 12.92, 1.055 * (c ** (1.0 / 2.4)) - 0.055)


def compute_static_weights_torch(
    depth: torch.Tensor,
    K: torch.Tensor,
    edge_width_px: int = DEFAULT_EDGE_WIDTH_PX,
    edge_step_ratio: float = DEFAULT_EDGE_STEP_RATIO,
    noise_reference_m: float = DEFAULT_NOISE_REFERENCE_M,
    grazing_floor: float = DEFAULT_GRAZING_FLOOR,
    min_static_weight: float = MIN_STATIC_WEIGHT,
) -> torch.Tensor:
    """
    Per-pixel BlendPCR static weights: distance to the nearest depth edge times surface quality.

    The edge term is the distance to the closest depth discontinuity along 8 directions, normalized by
    ``edge_width_px``. The quality term favors close points and surfaces facing the camera.

    Parameters
    ----------
    depth : torch.Tensor
        Depth map of shape (H, W) in meters. Pixels <= 0 are invalid.
    K : torch.Tensor
        Camera intrinsics of shape (3, 3).
    edge_width_px : int
        Search radius for discontinuities in pixels.
    edge_step_ratio : float
        Depth jump, relative to depth and step length, that counts as a discontinuity.
    noise_reference_m : float
        Distance in meters up to which the distance term is 1.
    grazing_floor : float
        Lower bound for the cosine between surface normal and view ray.
    min_static_weight : float
        Lower bound for the weight of valid pixels.

    Returns
    -------
    torch.Tensor
        Weights of shape (H, W) in [min_static_weight, 1] for valid pixels and 0 elsewhere.
    """
    H, W = depth.shape
    valid_mask = depth > 0.0

    dirs = [(0, 1), (0, -1), (1, 0), (-1, 0), (1, 1), (1, -1), (-1, 1), (-1, -1)]
    min_dist = torch.full((H, W), float(edge_width_px), dtype=torch.float32, device=depth.device)  # (H, W)
    pad = edge_width_px
    padded_depth = F.pad(depth, (pad, pad, pad, pad), mode='constant', value=0.0)  # (H + 2p, W + 2p)
    for dy, dx in dirs:
        dir_len = float(np.sqrt(dy * dy + dx * dx))
        prev = depth
        first_disc = torch.full((H, W), float(edge_width_px), dtype=torch.float32, device=depth.device)  # (H, W)
        found = torch.zeros((H, W), dtype=torch.bool, device=depth.device)  # (H, W)
        for s in range(1, edge_width_px + 1):
            y_shift = pad + dy * s
            x_shift = pad + dx * s
            zq = padded_depth[y_shift:y_shift + H, x_shift:x_shift + W]  # (H, W)
            is_disc = (zq <= 0.0) | (torch.abs(zq - prev) > edge_step_ratio * prev * dir_len)
            first_disc = torch.where(is_disc & (~found), float(s) * dir_len, first_disc)
            found = found | is_disc
            prev = zq
        min_dist = torch.minimum(min_dist, first_disc)
    w_edge = torch.clamp(min_dist / float(edge_width_px), 0.0, 1.0)  # (H, W)

    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    ys, xs = torch.meshgrid(
        torch.arange(H, device=depth.device, dtype=torch.float32),
        torch.arange(W, device=depth.device, dtype=torch.float32),
        indexing='ij'
    )
    pc = torch.stack([(xs - cx) * depth / fx, (ys - cy) * depth / fy, depth], dim=-1)  # (H, W, 3)

    pad_pc = F.pad(pc.permute(2, 0, 1), (1, 1, 1, 1), mode='replicate').permute(1, 2, 0)  # (H + 2, W + 2, 3)
    du = (pad_pc[1:H + 1, 2:W + 2] - pad_pc[1:H + 1, 0:W]) * 0.5  # (H, W, 3)
    dv = (pad_pc[2:H + 2, 1:W + 1] - pad_pc[0:H, 1:W + 1]) * 0.5  # (H, W, 3)
    normals = torch.cross(du, dv, dim=-1)  # (H, W, 3)
    norm_len = torch.linalg.norm(normals, dim=-1, keepdim=True)  # (H, W, 1)
    normals = torch.where(norm_len > 1e-6, normals / norm_len, torch.zeros_like(normals))

    d = torch.linalg.norm(pc, dim=-1)  # (H, W)
    pc_unit = torch.where(d.unsqueeze(-1) > 1e-6, -pc / d.unsqueeze(-1), torch.zeros_like(pc))  # (H, W, 3)
    grazing_cos = torch.abs(torch.sum(normals * pc_unit, dim=-1))  # (H, W)
    grazing_cos = torch.where(norm_len.squeeze(-1) > 1e-6, grazing_cos, torch.ones_like(grazing_cos))

    dist_term = torch.where(d > 0.0, torch.minimum(torch.ones_like(d), (noise_reference_m / d) ** 2), torch.ones_like(d))  # (H, W)
    w_quality = dist_term * torch.maximum(grazing_cos, torch.full_like(grazing_cos, grazing_floor))  # (H, W)

    w_static = torch.maximum(w_edge * w_quality, torch.full_like(w_edge, min_static_weight))  # (H, W)
    return torch.where(valid_mask, w_static, torch.zeros_like(w_static))


def render_blendpcr_views(
    rgbs: List[torch.Tensor],
    depths: List[torch.Tensor],
    Ks: List[torch.Tensor],
    w2cs: List[torch.Tensor],
    virt_K: torch.Tensor,
    virt_c2w: torch.Tensor,
    virt_size_hw: Tuple[int, int] = (1024, 1024),
    angular_exponent: float = DEFAULT_ANGULAR_EXPONENT,
    depth_tolerance_const_m: float = DEFAULT_DEPTH_TOLERANCE_M,
    depth_tolerance_ratio: float = DEFAULT_DEPTH_TOLERANCE_RATIO,
    kernel_sharpness: float = DEFAULT_KERNEL_SHARPNESS,
    splat_radius: float = DEFAULT_SPLAT_RADIUS,
    clean_pcd: bool = True,
    bgr2rgb: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Render RGB-D views into a virtual camera with BlendPCR blending.

    Points from all views are splatted into the virtual image with a Gaussian footprint. Only points close to the
    front-most surface are kept, and colors are averaged in linear light, weighted by the static weights and by
    how well each source ray agrees with the virtual ray.

    Parameters
    ----------
    rgbs : List[torch.Tensor]
        Colors of shape (H_i, W_i, 3), float in [0, 1].
    depths : List[torch.Tensor]
        Depths of shape (H_i, W_i) in meters. Pixels <= 0 are invalid.
    Ks : List[torch.Tensor]
        Intrinsics of shape (3, 3).
    w2cs : List[torch.Tensor]
        World-to-camera extrinsics of shape (4, 4).
    virt_K : torch.Tensor
        Virtual camera intrinsics of shape (3, 3).
    virt_c2w : torch.Tensor
        Virtual camera-to-world extrinsics of shape (4, 4).
    virt_size_hw : Tuple[int, int]
        Output size as (H, W).
    angular_exponent : float
        Exponent of the view-agreement weight.
    depth_tolerance_const_m : float
        Constant part of the tolerance behind the front surface, in meters.
    depth_tolerance_ratio : float
        Depth-proportional part of the tolerance behind the front surface.
    kernel_sharpness : float
        Sharpness of the Gaussian splat kernel.
    splat_radius : float
        Splat radius in pixels.
    clean_pcd : bool
        If True, drop pixels at depth jumps above 5 cm and remove statistical outliers per view.
    bgr2rgb : bool
        If True, swap the red and blue channels of the output.

    Returns
    -------
    Tuple[np.ndarray, np.ndarray]
        Blended color as uint8 of shape (H, W, 3) and blended depth in meters of shape (H, W).
    """
    H_v, W_v = virt_size_hw
    device = virt_c2w.device
    virt_w2c = torch.linalg.inv(virt_c2w)
    eye_virt = virt_c2w[:3, 3]
    fx_v, fy_v, cx_v, cy_v = virt_K[0, 0], virt_K[1, 1], virt_K[0, 2], virt_K[1, 2]

    all_pts_world = []
    all_colors_lin = []
    all_weights = []
    for rgb, depth, K, w2c in zip(rgbs, depths, Ks, w2cs):
        H_i, W_i = depth.shape
        valid = depth > 0.0  # (H_i, W_i)
        if not torch.any(valid):
            continue

        if clean_pcd:
            diff_y = torch.abs(depth[1:, :] - depth[:-1, :]) > 0.05  # (H_i - 1, W_i)
            diff_x = torch.abs(depth[:, 1:] - depth[:, :-1]) > 0.05  # (H_i, W_i - 1)
            edge_mask = torch.zeros_like(depth, dtype=torch.bool)  # (H_i, W_i)
            edge_mask[1:, :] |= diff_y
            edge_mask[:-1, :] |= diff_y
            edge_mask[:, 1:] |= diff_x
            edge_mask[:, :-1] |= diff_x
            depth = depth.clone()
            depth[edge_mask] = 0.0
            valid = depth > 0.0
            if not torch.any(valid):
                continue

        c2w = torch.linalg.inv(w2c)
        cam_center = c2w[:3, 3]
        w_static = compute_static_weights_torch(depth, K)  # (H_i, W_i)

        fx_i, fy_i, cx_i, cy_i = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
        ys, xs = torch.meshgrid(
            torch.arange(H_i, device=depth.device, dtype=torch.float32),
            torch.arange(W_i, device=depth.device, dtype=torch.float32),
            indexing='ij'
        )
        pc = torch.stack([(xs - cx_i) * depth / fx_i, (ys - cy_i) * depth / fy_i, depth], dim=-1)  # (H_i, W_i, 3)
        pw = torch.matmul(pc.view(-1, 3), c2w[:3, :3].T) + c2w[:3, 3]  # (H_i * W_i, 3)

        pw_valid = pw[valid.view(-1)]  # (P, 3)
        colors_lin_valid = srgb_to_linear(rgb.view(-1, 3)[valid.view(-1)])  # (P, 3)
        w_static_valid = w_static.view(-1)[valid.view(-1)]  # (P,)

        if clean_pcd and pw_valid.shape[0] > 100:
            pcd_frame = o3d.geometry.PointCloud()
            pcd_frame.points = o3d.utility.Vector3dVector(pw_valid.detach().cpu().numpy().astype(np.float64))
            _, ind_sor = pcd_frame.remove_statistical_outlier(nb_neighbors=20, std_ratio=1.5)
            ind_sor = np.asarray(ind_sor)
            if len(ind_sor) > 50:
                ind_torch = torch.from_numpy(ind_sor).to(device=device, dtype=torch.long)
                pw_valid = pw_valid[ind_torch]
                colors_lin_valid = colors_lin_valid[ind_torch]
                w_static_valid = w_static_valid[ind_torch]

        ray_cam = pw_valid - cam_center.unsqueeze(0)  # (P, 3)
        ray_eye = pw_valid - eye_virt.unsqueeze(0)  # (P, 3)
        len_cam = torch.linalg.norm(ray_cam, dim=-1, keepdim=True)  # (P, 1)
        len_eye = torch.linalg.norm(ray_eye, dim=-1, keepdim=True)  # (P, 1)
        cos_sim = torch.sum(ray_cam * ray_eye, dim=-1, keepdim=True) / torch.clamp(len_cam * len_eye, min=1e-8)  # (P, 1)
        w_view = (torch.clamp((cos_sim + 1.0) * 0.5, 0.0, 1.0) ** angular_exponent).squeeze(-1)  # (P,)

        all_pts_world.append(pw_valid)
        all_colors_lin.append(colors_lin_valid)
        all_weights.append(torch.clamp(w_static_valid * w_view, min=MIN_FRAGMENT_WEIGHT))

    if not all_pts_world:
        return np.zeros((H_v, W_v, 3), dtype=np.uint8), np.zeros((H_v, W_v), dtype=np.float32)

    pts_world = torch.cat(all_pts_world, dim=0)  # (P, 3)
    colors_lin = torch.cat(all_colors_lin, dim=0)  # (P, 3)
    weights = torch.cat(all_weights, dim=0)  # (P,)

    pts_v = torch.matmul(pts_world, virt_w2c[:3, :3].T) + virt_w2c[:3, 3]  # (P, 3)
    X_v, Y_v, Z_v = pts_v[:, 0], pts_v[:, 1], pts_v[:, 2]
    in_front = Z_v > 0.05
    u_v = fx_v * (X_v / torch.clamp(Z_v, min=0.05)) + cx_v  # (P,)
    v_v = fy_v * (Y_v / torch.clamp(Z_v, min=0.05)) + cy_v  # (P,)
    in_bounds = in_front & (u_v >= 1.0) & (u_v < (W_v - 2.0)) & (v_v >= 1.0) & (v_v < (H_v - 2.0))
    u_v = u_v[in_bounds]
    v_v = v_v[in_bounds]
    Z_v = Z_v[in_bounds]
    colors_lin = colors_lin[in_bounds]
    weights = weights[in_bounds]
    ix = torch.round(u_v).long()
    iy = torch.round(v_v).long()

    z_front = torch.full((H_v, W_v), 1e6, device=device)  # (H_v, W_v)
    z_front.view(-1).scatter_reduce_(0, iy * W_v + ix, Z_v, reduce='amin', include_self=True)
    z_front_dilated = -F.max_pool2d(-z_front[None, None], kernel_size=3, stride=1, padding=1).squeeze()  # (H_v, W_v)

    z_f_sample = z_front_dilated[iy, ix]
    tolerance = depth_tolerance_const_m + depth_tolerance_ratio * torch.clamp(z_f_sample, min=0.0)
    valid_frag = (Z_v - z_f_sample) <= tolerance
    z_sub = Z_v[valid_frag]
    c_sub = colors_lin[valid_frag]
    w_sub = weights[valid_frag]
    ix_sub = ix[valid_frag]
    iy_sub = iy[valid_frag]

    accum_color = torch.zeros((H_v * W_v, 3), device=device)
    accum_weight = torch.zeros((H_v * W_v, 1), device=device)
    accum_depth = torch.zeros((H_v * W_v, 1), device=device)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            r2 = (dx ** 2 + dy ** 2) / (splat_radius ** 2)
            if r2 > 1.0:
                continue
            kw = float(np.exp(-kernel_sharpness * r2))
            frag_w = torch.clamp(w_sub * kw, min=MIN_FRAGMENT_WEIGHT)  # (F,)
            frag_cw = c_sub * frag_w.unsqueeze(1)  # (F, 3)
            frag_zw = z_sub.unsqueeze(1) * frag_w.unsqueeze(1)  # (F, 1)
            px = ix_sub + dx
            py = iy_sub + dy
            in_p = (px >= 0) & (px < W_v) & (py >= 0) & (py < H_v)
            lin_p = py[in_p] * W_v + px[in_p]
            accum_weight.scatter_add_(0, lin_p.unsqueeze(1), frag_w[in_p].unsqueeze(1))
            accum_color.scatter_add_(0, lin_p.unsqueeze(1).expand(-1, 3), frag_cw[in_p])
            accum_depth.scatter_add_(0, lin_p.unsqueeze(1), frag_zw[in_p])

    has_surf = (accum_weight > 0.0).squeeze(-1)  # (H_v * W_v,)
    out_linear = torch.zeros((H_v * W_v, 3), device=device)
    out_linear[has_surf] = accum_color[has_surf] / accum_weight[has_surf]
    out_depth = torch.zeros((H_v * W_v, 1), device=device)
    out_depth[has_surf] = accum_depth[has_surf] / accum_weight[has_surf]

    out_srgb = linear_to_srgb(out_linear.view(H_v, W_v, 3))  # (H_v, W_v, 3)
    blended_rgb = torch.clamp(out_srgb * 255.0 + 0.5, 0.0, 255.0).byte().cpu().numpy()
    blended_depth = out_depth.view(H_v, W_v).cpu().numpy()
    if bgr2rgb:
        blended_rgb = cv2.cvtColor(blended_rgb, cv2.COLOR_BGR2RGB)
    return blended_rgb, blended_depth


def blend_point_cloud(
    views: Sequence[RGBDImage],
    target_w2c: np.ndarray,
    *,
    voxel_size_m: float = 0.01,
    angle_power: float = DEFAULT_ANGULAR_EXPONENT,
    refine_registration: Optional[Literal['pauly', 'deformation_pyramid']] = None,
) -> o3d.geometry.PointCloud:
    """
    Fuse synchronized RGB-D views into one point cloud, weighted by view agreement with a target camera.

    Each point is weighted by how well its source ray agrees with the ray from the target camera. Points are
    then merged per voxel with weighted averages of position and color.

    Parameters
    ----------
    views : Sequence[RGBDImage]
        Views to fuse. Views without color or depth are skipped.
    target_w2c : np.ndarray
        Target world-to-camera extrinsics of shape (4, 4).
    voxel_size_m : float
        Voxel size in meters.
    angle_power : float
        Exponent of the view-agreement weight.
    refine_registration : Optional[Literal['pauly', 'deformation_pyramid']]
        Accepted for compatibility and currently ignored: views are fused without non-rigid refinement.

    Returns
    -------
    o3d.geometry.PointCloud
        Fused points and colors.
    """
    views = list(views)
    if not views:
        raise ValueError("views cannot be empty")
    if voxel_size_m <= 0:
        raise ValueError("voxel_size_m must be > 0")

    target_w2c = np.asarray(target_w2c, dtype=np.float32)
    target_pos = np.linalg.inv(target_w2c)[:3, 3]

    points_chunks: List[np.ndarray] = []
    colors_chunks: List[np.ndarray] = []
    weights_chunks: List[np.ndarray] = []
    for view in views:
        if view.depth is None or view.rgb is None:
            continue
        pcd_src = view.unproject()
        pts = pcd_src.points[pcd_src.valid]  # (P, 3)
        cols = pcd_src.colors[pcd_src.valid]  # (P, 3)
        if pts.shape[0] == 0:
            continue

        src_pos = np.linalg.inv(view.extrinsic_w2c)[:3, 3]
        src_dirs = pts - src_pos[None, :]  # (P, 3)
        src_dirs /= np.maximum(np.linalg.norm(src_dirs, axis=-1, keepdims=True), 1e-8)
        tgt_dirs = pts - target_pos[None, :]  # (P, 3)
        tgt_dirs /= np.maximum(np.linalg.norm(tgt_dirs, axis=-1, keepdims=True), 1e-8)
        cos_sim = np.sum(src_dirs * tgt_dirs, axis=1)  # (P,)
        w_view = np.clip((cos_sim + 1.0) * 0.5, 0.0, 1.0) ** angle_power  # (P,)

        points_chunks.append(pts.astype(np.float32))
        colors_chunks.append(cols.astype(np.float32))
        weights_chunks.append(w_view.astype(np.float32))

    if not points_chunks:
        return o3d.geometry.PointCloud()

    points_all = np.concatenate(points_chunks, axis=0)  # (P, 3)
    colors_all = np.concatenate(colors_chunks, axis=0)  # (P, 3)
    weights_all = np.concatenate(weights_chunks, axis=0)  # (P,)

    voxel_ids = np.floor(points_all / voxel_size_m).astype(np.int64)  # (P, 3)
    _, inverse = np.unique(voxel_ids, axis=0, return_inverse=True)
    num_voxels = int(inverse.max()) + 1
    weighted_points = points_all * weights_all[:, None]
    weighted_colors = colors_all * weights_all[:, None]
    weight_sums = np.bincount(inverse, weights=weights_all, minlength=num_voxels).astype(np.float32)  # (V,)
    point_sums = np.stack(
        [np.bincount(inverse, weights=weighted_points[:, dim], minlength=num_voxels) for dim in range(3)],
        axis=1,
    ).astype(np.float32)  # (V, 3)
    color_sums = np.stack(
        [np.bincount(inverse, weights=weighted_colors[:, dim], minlength=num_voxels) for dim in range(3)],
        axis=1,
    ).astype(np.float32)  # (V, 3)

    valid = weight_sums > 1e-8
    if not np.any(valid):
        return o3d.geometry.PointCloud()

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(point_sums[valid] / weight_sums[valid, None])
    pcd.colors = o3d.utility.Vector3dVector(color_sums[valid] / weight_sums[valid, None])
    return pcd
