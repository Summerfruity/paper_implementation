#
# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use 
# under the terms of the LICENSE.md file.
#
# For inquiries contact  george.drettakis@inria.fr
#

import math
from typing import Optional, TYPE_CHECKING

import torch

from diff_gaussian_rasterization import GaussianRasterizationSettings, GaussianRasterizer
from gaussian_renderer.shape_transform import ShapeTransformNetwork, quaternion_multiply, quaternion_normalize
from utils.sh_utils import eval_sh

if TYPE_CHECKING:
    from scene.gaussian_model import GaussianModel

def _maybe_apply_shape_transform(pc: 'GaussianModel', shape_net: Optional[ShapeTransformNetwork], view_dirs: torch.Tensor):
    if shape_net is None or not pc.use_shape_transform:
        return pc.get_scaling, pc.get_rotation

    positions = pc.get_xyz.detach()
    log_scales = pc._scaling.detach()
    base_scales = pc.get_scaling
    base_rotations = pc.get_rotation
    rotations_raw = pc._rotation.detach()
    view_dirs = view_dirs.detach()

    scale_multiplier, delta_rot_quat = shape_net(
        positions,
        log_scales,
        rotations_raw,
        view_dirs,
    )

    adjusted_scales = base_scales * scale_multiplier
    adjusted_rotations = quaternion_multiply(delta_rot_quat, base_rotations)
    adjusted_rotations = quaternion_normalize(adjusted_rotations)

    return adjusted_scales, adjusted_rotations


def render(viewpoint_camera, pc : 'GaussianModel', pipe, bg_color : torch.Tensor, scaling_modifier = 1.0, override_color = None):
    """
    Render the scene. 
    
    Background tensor (bg_color) must be on GPU!
    """
 
    # Create zero tensor. We will use it to make pytorch return gradients of the 2D (screen-space) means
    screenspace_points = torch.zeros_like(pc.get_xyz, dtype=pc.get_xyz.dtype, requires_grad=True, device="cuda") + 0
    try:
        screenspace_points.retain_grad()
    except:
        pass

    # Set up rasterization configuration
    tanfovx = math.tan(viewpoint_camera.FoVx * 0.5)
    tanfovy = math.tan(viewpoint_camera.FoVy * 0.5)
    # print("viewmatrix")
    # print(viewpoint_camera.world_view_transform)
    # print("projmatrix")
    # print(viewpoint_camera.full_proj_transform.size())

    raster_settings = GaussianRasterizationSettings(
        image_height=int(viewpoint_camera.image_height),
        image_width=int(viewpoint_camera.image_width),
        tanfovx=tanfovx,
        tanfovy=tanfovy,
        bg=bg_color,
        scale_modifier=scaling_modifier,
        viewmatrix=viewpoint_camera.world_view_transform,
        projmatrix=viewpoint_camera.full_proj_transform,
        sh_degree=pc.active_sh_degree,
        campos=viewpoint_camera.camera_center,
        prefiltered=False,
        debug=pipe.debug,
    )

    rasterizer = GaussianRasterizer(raster_settings=raster_settings)

    means3D = pc.get_xyz
    means2D = screenspace_points
    opacity = pc.get_opacity

    # If precomputed 3d covariance is provided, use it. If not, then it will be computed from
    # scaling / rotation by the rasterizer.
    scales = None
    rotations = None
    cov3D_precomp = None
    if pipe.compute_cov3D_python:
        cov3D_precomp = pc.get_covariance(scaling_modifier)
    else:
        if pc.shape_transform_network is not None:
            center = viewpoint_camera.camera_center
            if center.dim() == 1:
                view_dirs = pc.get_xyz - center
            else:
                view_dirs = (pc.get_xyz.unsqueeze(0) - center.unsqueeze(1)).mean(dim=0)
            view_dirs = view_dirs / view_dirs.norm(dim=1, keepdim=True).clamp_min(1e-6)
            scales, rotations = _maybe_apply_shape_transform(
                pc,
                pc.shape_transform_network,
                view_dirs
            )
        else:
            scales = pc.get_scaling
            rotations = pc.get_rotation

    # If precomputed colors are provided, use them. Otherwise, if it is desired to precompute colors
    # from SHs in Python, do it. If not, then SH -> RGB conversion will be done by rasterizer.
    shs = None
    colors_precomp = None
    if override_color is None:
        if pipe.convert_SHs_python:
            shs_view = pc.get_features.transpose(1, 2).view(-1, 3, (pc.max_sh_degree+1)**2)
            dir_pp = (pc.get_xyz - viewpoint_camera.camera_center.repeat(pc.get_features.shape[0], 1))
            dir_pp_normalized = dir_pp/dir_pp.norm(dim=1, keepdim=True)
            sh2rgb = eval_sh(pc.active_sh_degree, shs_view, dir_pp_normalized)
            colors_precomp = torch.clamp_min(sh2rgb + 0.5, 0.0)
        else:
            shs = pc.get_features
    else:
        colors_precomp = override_color

    # Rasterize visible Gaussians to image, obtain their radii (on screen). 
    raster_out = rasterizer(
        means3D = means3D,
        means2D = means2D,
        shs = shs,
        colors_precomp = colors_precomp,
        opacities = opacity,
        scales = scales,
        rotations = rotations,
        cov3D_precomp = cov3D_precomp)

    if isinstance(raster_out, (tuple, list)):
        rendered_image = raster_out[0]
        radii = raster_out[1]
    else:
        rendered_image = raster_out
        radii = torch.zeros_like(means3D[:, 0])

    # Those Gaussians that were frustum culled or had a radius of 0 were not visible.
    # They will be excluded from value updates used in the splitting criteria.
    return {"render": rendered_image,
            "viewspace_points": screenspace_points,
            "visibility_filter" : radii > 0,
            "radii": radii}

def Nrender(viewpoint_camera, pc : 'GaussianModel', pipe, bg_color : torch.Tensor, imname, scaling_modifier = 1.0, override_color = None):
    """
    Render the scene. 
    
    Background tensor (bg_color) must be on GPU!
    """
    rendered_images_list = []
    radii_list = []
    visility_filters = []

    # Create zero tensor. We will use it to make pytorch return gradients of the 2D (screen-space) means
    screenspace_points = torch.zeros_like(pc.get_xyz, dtype=pc.get_xyz.dtype, requires_grad=True, device="cuda") + 0
    try:
        screenspace_points.retain_grad()
    except:
        pass

    # Set up rasterization configuration
    tanfovx = math.tan(viewpoint_camera.FoVx * 0.5)
    tanfovy = math.tan(viewpoint_camera.FoVy * 0.5)
    means3D = pc.get_xyz
    means2D = screenspace_points
    opacity = pc.get_opacity

    # If precomputed 3d covariance is provided, use it. If not, then it will be computed from
    # scaling / rotation by the rasterizer.
    scales = None
    rotations = None
    cov3D_precomp = None
    if pipe.compute_cov3D_python:
        cov3D_precomp = pc.get_covariance(scaling_modifier)
    else:
        if pc.shape_transform_network is not None:
            center = viewpoint_camera.camera_center
            if center.dim() == 1:
                view_dirs = pc.get_xyz - center
            else:
                dirs = []
                for i in range(center.shape[0]):
                    cur = pc.get_xyz - center[i]
                    cur = cur / cur.norm(dim=1, keepdim=True).clamp_min(1e-6)
                    dirs.append(cur)
                view_dirs = torch.stack(dirs, dim=0).mean(dim=0)
            view_dirs = view_dirs / view_dirs.norm(dim=1, keepdim=True).clamp_min(1e-6)
            scales, rotations = _maybe_apply_shape_transform(
                pc,
                pc.shape_transform_network,
                view_dirs
            )
        else:
            scales = pc.get_scaling
            rotations = pc.get_rotation
    
    # If precomputed colors are provided, use them. Otherwise, if it is desired to precompute colors
    # from SHs in Python, do it. If not, then SH -> RGB conversion will be done by rasterizer.
    shs = None
    colors_precomp = None
    if override_color is None:
        if pipe.convert_SHs_python:
            shs_view = pc.get_features.transpose(1, 2).view(-1, 3, (pc.max_sh_degree+1)**2)
            dir_pp = (pc.get_xyz - viewpoint_camera.camera_center.repeat(pc.get_features.shape[0], 1))
            dir_pp_normalized = dir_pp/dir_pp.norm(dim=1, keepdim=True)
            sh2rgb = eval_sh(pc.active_sh_degree, shs_view, dir_pp_normalized)
            colors_precomp = torch.clamp_min(sh2rgb + 0.5, 0.0)
        else:
            shs = pc.get_features
    else:
        colors_precomp = override_color

    for i in range(5):
        raster_settings = GaussianRasterizationSettings(
            image_height=int(viewpoint_camera.image_height),
            image_width=int(viewpoint_camera.image_width),
            tanfovx=tanfovx,
            tanfovy=tanfovy,
            bg=bg_color,
            scale_modifier=scaling_modifier,
            viewmatrix=viewpoint_camera.world_view_transform[i],
            projmatrix=viewpoint_camera.full_proj_transform[i],
            sh_degree=pc.active_sh_degree,
            campos=viewpoint_camera.camera_center[i],
            prefiltered=False,
            debug=pipe.debug,
        )
        rasterizer = GaussianRasterizer(raster_settings=raster_settings)
        # Rasterize visible Gaussians to image, obtain their radii (on screen). 
        raster_out = rasterizer(
            means3D = means3D,
            means2D = means2D,
            shs = shs,
            colors_precomp = colors_precomp,
            opacities = opacity,
            scales = scales,
            rotations = rotations,
            cov3D_precomp = cov3D_precomp)
        if isinstance(raster_out, (tuple, list)):
            rendered_image = raster_out[0]
            radii = raster_out[1]
        else:
            rendered_image = raster_out
            radii = torch.zeros_like(means3D[:, 0])
        rendered_images_list.append(rendered_image)
        radii_list.append(radii.float())

    if radii_list:
        radii = torch.mean(torch.stack(radii_list), dim=0)
        visility_filter = radii > 0.0
    else:
        radii = torch.zeros_like(means3D[:, 0])
        visility_filter = torch.zeros_like(radii, dtype=torch.bool)


    # Those Gaussians that were frustum culled or had a radius of 0 were not visible.
    # They will be excluded from value updates used in the splitting criteria.
    #radii, tensor一次元
    return {"render": rendered_images_list,
            "viewspace_points": screenspace_points,
            "visibility_filter" : visility_filter,
            "radii": radii}
