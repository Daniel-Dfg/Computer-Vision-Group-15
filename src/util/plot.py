from util.geometry import normalize

from camera.camera import Camera
from image.dataset import DatasetInfo

import matplotlib.pyplot as plt

from mpl_toolkits.mplot3d import Axes3D

import numpy as np
import numpy.typing as npt


# This is all for debugging

def plot_points(points: npt.NDArray[np.float64], ax: Axes3D, **params):
    ax.scatter(points[:, 0], points[:, 1], points[:, 2], **params) # type: ignore

def plot_sphere(center: npt.NDArray[np.float64], radius: float, ax: Axes3D, **params):
    u, v = np.mgrid[0:2 * np.pi:10j, 0:np.pi:10j]

    x = radius * np.outer(np.cos(u), np.sin(v)) + center[0]
    y = radius * np.outer(np.sin(u), np.sin(v)) + center[1]
    z = radius * np.outer(np.ones(np.size(u)), np.cos(v)) + center[2]

    ax.plot_wireframe(x, y, z, **params)

def plot_ray(origin: npt.NDArray[np.float64], direction: npt.NDArray[np.float64], ray_size: float, ax: Axes3D, **params):
    _dir = np.asarray([origin, origin + direction * ray_size])

    ax.plot(_dir[:, 0], _dir[:, 1], _dir[:, 2], **params)
    ax.scatter(_dir[0, 0], _dir[0, 1], _dir[0, 2], **params)

def plot_camera(camera: Camera, id: int, ray_size: float, ax: Axes3D, **params):
    center = camera.C.flatten()
    # center = camera.t.flatten()
    plot_ray(center, camera.principal_ray_direction(), ray_size, ax, **params)
    # plot_ray(center, camera.R[:, 2], ray_size, ax, **params)

    ax.text(center[0], center[1], center[2], f"Camera {id}")

def plot_common_visible_points(cam1: Camera, cam2: Camera, points: npt.NDArray[np.float64], ds: DatasetInfo, ax: Axes3D, **params):
    p1 = cam1.get_visible_points(points, ds.image_width, ds.image_height)
    p2 = cam2.get_visible_points(points, ds.image_width, ds.image_height)

    vis = np.logical_and(p1, p2)

    print(vis)

    plot_points(points[vis], ax, color="green", **params)
    plot_points(points[np.logical_not(vis)], ax, color="red", **params)

def plot_visible_points(cam: Camera, points: npt.NDArray[np.float64], ds: DatasetInfo, ax: Axes3D, **params):
    vis = cam.get_visible_points(points, ds.image_width, ds.image_height)

    plot_points(points[vis], ax, color="green", **params)
    plot_points(points[np.logical_not(vis)], ax, color="red", **params)

def plot_placed_spheres(cam1: Camera, cam2: Camera, ds: DatasetInfo, ax: Axes3D, **params):
    mean_depth = (ds.min_depth + ds.max_depth) / 2.
    offset = (ds.max_depth - ds.min_depth) / 10. * 2

    # ref_space_spheres = np.array([
    #     [0., 0., mean_depth],
    #     [-offset, 0., mean_depth], [offset, 0., mean_depth],
    #     [0., -offset, mean_depth], [0., offset, mean_depth],
    # ])

    mid1 = ((cam1.C + cam2.C) / 2.).T.flatten()
    mid2 = mid1 + (cam1.principal_ray_direction() + cam2.principal_ray_direction()) / 2.
    mid_ray = normalize(mid2 - mid1)

    mid_sphere = mid1 + mid_ray * mean_depth
    print("mid_ray:", mid_ray)
    print("cam1 c:", cam1.C.T)
    print("cam2 c:", cam2.C.T)

    plot_ray(mid1.flatten(), mid_ray, ds.max_depth, ax, color="purple")

    # print(mid_ray)

    world_spheres = np.array([
        mid_sphere,
        mid_sphere + (-offset, 0., 0.), mid_sphere + (offset, 0., 0.),
        mid_sphere + (0., -offset, 0.), mid_sphere + (0., offset, 0.)
    ])

    # print(world_spheres)

    # world_spheres = camera.camera_points_to_world_space(ref_space_spheres)

    for sphere in world_spheres:
        plot_sphere(sphere, offset / 2., ax, **params)
    
    return world_spheres
