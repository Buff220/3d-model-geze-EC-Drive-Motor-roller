import struct
import numpy as np


def generate_roller_stl(
    output_path: str = "geze_roller_50x18.stl",
    outer_diameter: float = 50.0,   # Max outer rim diameter (mm)
    inner_diameter: float = 35.2,   # Inner hole diameter (35mm bearing + clearance)
    groove_diameter: float = 40.5,  # Narrowest middle groove diameter (mm)
    height: float = 18.0,           # Total axial height / thickness along Z (mm)
    rim_fillet: float = 1.6,        # Rounding radius on outer top/bottom rim edges (mm)
    bore_fillet: float = 0.8,       # Rounding radius on inner hole top/bottom edges (mm)
    radial_segments: int = 180,     # Smoothness around the circle
    profile_points: int = 180,      # Smoothness around the cross-section
) -> None:
    r_out = outer_diameter / 2.0
    r_in = inner_diameter / 2.0
    r_groove = groove_diameter / 2.0
    half_h = height / 2.0

    # Clamp fillets safely within geometry limits
    max_fillet = min(rim_fillet, half_h * 0.35, (r_out - r_groove) * 0.45)
    rf = max(0.05, max_fillet)
    bf = max(0.05, min(bore_fillet, half_h * 0.25, (r_out - r_in) * 0.2))

    # Build a closed 2D cross-section loop (r, z) in counter-clockwise order:
    # 1. Outer wall from bottom rim edge (-half_h + rf) to top rim edge (+half_h - rf)
    #    using a smooth cosine curve (flat tangent at rims and center, like the left model)
    z_mid = np.linspace(-half_h + rf, half_h - rf, profile_points // 2)
    u_mid = z_mid / max(1e-6, (half_h - rf))
    # Smooth spool curve: 0 at center (u=0), 1 at top/bottom rims (|u|=1)
    s_mid = 0.5 * (1.0 - np.cos(np.pi * u_mid))
    r_mid = r_groove + (r_out - r_groove) * s_mid

    # 2. Top-outer fillet arc from (r_out, half_h - rf) around to (r_out - rf, half_h)
    ang_top_out = np.linspace(0.0, np.pi / 2.0, 16, endpoint=False)
    r_top_out = (r_out - rf) + rf * np.cos(ang_top_out)
    z_top_out = (half_h - rf) + rf * np.sin(ang_top_out)

    # 3. Top flat face from (r_out - rf, half_h) inward to (r_in + bf, half_h)
    r_top_flat = np.linspace(r_out - rf, r_in + bf, 20, endpoint=False)
    z_top_flat = np.full_like(r_top_flat, half_h)

    # 4. Top-inner fillet arc from (r_in + bf, half_h) down to (r_in, half_h - bf)
    ang_top_in = np.linspace(np.pi / 2.0, np.pi, 12, endpoint=False)
    r_top_in = (r_in + bf) + bf * np.cos(ang_top_in)
    z_top_in = (half_h - bf) + bf * np.sin(ang_top_in)

    # 5. Inner bore wall from (r_in, half_h - bf) down to (r_in, -half_h + bf)
    z_in_wall = np.linspace(half_h - bf, -half_h + bf, 30, endpoint=False)
    r_in_wall = np.full_like(z_in_wall, r_in)

    # 6. Bottom-inner fillet arc from (r_in, -half_h + bf) to (r_in + bf, -half_h)
    ang_bot_in = np.linspace(np.pi, 1.5 * np.pi, 12, endpoint=False)
    r_bot_in = (r_in + bf) + bf * np.cos(ang_bot_in)
    z_bot_in = (-half_h + bf) + bf * np.sin(ang_bot_in)

    # 7. Bottom flat face from (r_in + bf, -half_h) outward to (r_out - rf, -half_h)
    r_bot_flat = np.linspace(r_in + bf, r_out - rf, 20, endpoint=False)
    z_bot_flat = np.full_like(r_bot_flat, -half_h)

    # 8. Bottom-outer fillet arc from (r_out - rf, -half_h) up to (r_out, -half_h + rf)
    ang_bot_out = np.linspace(1.5 * np.pi, 2.0 * np.pi, 16, endpoint=False)
    r_bot_out = (r_out - rf) + rf * np.cos(ang_bot_out)
    z_bot_out = (-half_h + rf) + rf * np.sin(ang_bot_out)

    r_loop = np.concatenate([
        r_mid, r_top_out, r_top_flat, r_top_in,
        r_in_wall, r_bot_in, r_bot_flat, r_bot_out
    ])
    z_loop = np.concatenate([
        z_mid, z_top_out, z_top_flat, z_top_in,
        z_in_wall, z_bot_in, z_bot_flat, z_bot_out
    ])

    n_prof = len(r_loop)
    theta = np.linspace(0.0, 2.0 * np.pi, radial_segments, endpoint=False)
    cos_th = np.cos(theta)[None, :]
    sin_th = np.sin(theta)[None, :]

    x = r_loop[:, None] * cos_th
    y = r_loop[:, None] * sin_th
    z = np.broadcast_to(z_loop[:, None], (n_prof, radial_segments))
    verts = np.stack((x, y, z), axis=-1)

    n_idx = np.arange(n_prof)
    n_next = (n_idx + 1) % n_prof
    m_idx = np.arange(radial_segments)
    m_next = (m_idx + 1) % radial_segments

    nn, mm = np.meshgrid(n_next, m_idx, indexing="ij")
    n0, m0 = np.meshgrid(n_idx, m_idx, indexing="ij")
    _, m1 = np.meshgrid(n_idx, m_next, indexing="ij")

    v00 = verts[n0, m0]
    v10 = verts[nn, m0]
    v11 = verts[nn, m1]
    v01 = verts[n0, m1]

    tri1 = np.stack((v00, v10, v11), axis=-2)
    tri2 = np.stack((v00, v11, v01), axis=-2)
    tris = np.concatenate((tri1, tri2), axis=0).reshape(-1, 3, 3)

    # Orient normals outward
    signed_vol = np.einsum("ij,ij->i", tris[:, 0], np.cross(tris[:, 1], tris[:, 2]))
    if np.sum(signed_vol) < 0:
        tris = tris[:, ::-1, :]

    e1 = tris[:, 1] - tris[:, 0]
    e2 = tris[:, 2] - tris[:, 0]
    normals = np.cross(e1, e2)
    norms = np.linalg.norm(normals, axis=1, keepdims=True)
    normals = np.divide(normals, norms, out=np.zeros_like(normals), where=norms > 0)

    num_tris = tris.shape[0]
    header = b"GEZE ECdrive roller 50x18mm rounded".ljust(80, b" ")
    with open(output_path, "wb") as f:
        f.write(header)
        f.write(struct.pack("<I", num_tris))
        for n, tri in zip(normals, tris):
            f.write(struct.pack("<12fH", *(list(n) + list(tri.flatten()) + [0])))

    print(f"Saved {num_tris} triangles to '{output_path}'")


if __name__ == "__main__":
    generate_roller_stl()