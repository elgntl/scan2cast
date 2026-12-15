import os
import sys

import numpy as np
import pytest
import trimesh

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def horseshoe(width=10.0, radius=25.0, sweep=1.5 * np.pi, n=240, rows=8, height=6.0):
    """Synthetic open arch scan, teeth up: a horseshoe-shaped dome with an open rim at z=0."""
    t = np.linspace(-sweep / 2, sweep / 2, n)
    verts = []
    for f in np.linspace(-0.5, 0.5, rows):
        r = radius + f * width
        z = height * (1 - (2 * f) ** 2)
        verts.append(np.column_stack([r * np.cos(t), r * np.sin(t), np.full(n, z)]))
    verts = np.vstack(verts)
    faces = []
    for k in range(rows - 1):
        for i in range(n - 1):
            a, b = k * n + i, (k + 1) * n + i
            faces += [[a, b, b + 1], [a, b + 1, a + 1]]
    return trimesh.Trimesh(verts, faces)


def dome(n=300, lobes=0, depth=0.0, r=25.0, height=8.0, rings=12):
    """Synthetic open dome whose rim is round (lobes=0) or wavy."""
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    rad = r * (1 + depth * np.cos(lobes * t))
    outline = np.column_stack([rad * np.cos(t), rad * np.sin(t)])
    verts = []
    for k in range(rings):
        f = 1 - k / rings
        verts.append(np.column_stack([outline * f, np.full(n, height * (1 - f ** 2))]))
    verts = np.vstack(verts + [np.array([[0, 0, height]])])
    faces = []
    for k in range(rings - 1):
        for i in range(n):
            j = (i + 1) % n
            a, b = k * n, (k + 1) * n
            faces += [[a + i, a + j, b + j], [a + i, b + j, b + i]]
    top = (rings - 1) * n
    faces += [[top + i, top + (i + 1) % n, len(verts) - 1] for i in range(n)]
    return trimesh.Trimesh(verts, faces)


@pytest.fixture
def arch():
    return horseshoe()
