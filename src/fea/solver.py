import numpy as np
import gmsh
import pyvista as pv
from scipy.integrate import quad
from skfem import MeshTet, ElementTetP2, ElementVector, Basis, asm, enforce, solve
from skfem.models.elasticity import linear_elasticity, lame_parameters


def compute_fatigue_and_paris_life(max_stress_mpa: float, mat: dict) -> dict:
    """Computes S-N crack initiation cycles (Basquin+Goodman) and Paris' Law propagation cycles."""
    if max_stress_mpa <= 1.0:
        return {"initiation_cycles": 1e9, "propagation_cycles": 1e9, "total_life_cycles": 1e9}

    # 1. Crack Initiation (Zero-to-Max cyclic load: R = 0)
    sigma_a = 0.5 * max_stress_mpa
    sigma_m = 0.5 * max_stress_mpa
    uts = mat["uts_mpa"]

    if sigma_m >= uts:
        n_init = 0.0
    else:
        sigma_ar = sigma_a / (1.0 - (sigma_m / uts))
        n_init = 0.5 * (sigma_ar / mat["fatigue_strength_coeff_mpa"]) ** (1.0 / mat["fatigue_exponent_b"])
        n_init = float(np.clip(n_init, 0.0, 1e9))

    # 2. Crack Propagation via Paris' Law: da/dN = C * (Delta_K)^m
    a0 = mat["initial_flaw_mm"] / 1000.0  # convert mm to meters
    Y = 1.12  # Edge crack geometry correction factor
    kc = mat["fracture_toughness_kc"]

    # Critical crack length a_c where K_max = K_Ic
    a_c = (kc / (Y * max_stress_mpa)) ** 2 / np.pi

    if a_c <= a0:
        n_prop = 0.0
    else:
        C = mat["paris_C"]
        m = mat["paris_m"]

        def integrand(a):
            delta_k = Y * max_stress_mpa * np.sqrt(np.pi * a)
            return 1.0 / (C * (delta_k ** m))

        n_prop, _ = quad(integrand, a0, a_c)
        n_prop = float(np.clip(n_prop, 0.0, 1e9))

    return {
        "initiation_cycles": int(n_init),
        "propagation_cycles": int(n_prop),
        "total_life_cycles": int(n_init + n_prop),
        "critical_crack_mm": round(a_c * 1000.0, 2),
    }


def evaluate_bracket_fea(
    step_path: str,
    params: dict,
    cfg: dict,
    screenshot_path: str | None = None,
) -> dict:
    """Meshes STEP geometry, runs quadratic 3D FEA, extracts region stresses & fatigue life."""
    mat = cfg["material"]
    load = cfg["load_case"]
    leg_height = float(params["leg_height"])
    leg_length = float(params["leg_length"])
    thickness = float(params["thickness"])
    mesh_size = float(load["mesh_size_mm"])

    # 1. Gmsh tetrahedral meshing
    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 0)
    gmsh.model.add("bracket_eval")
    try:
        gmsh.model.occ.importShapes(step_path)
        gmsh.model.occ.synchronize()
        gmsh.option.setNumber("Mesh.CharacteristicLengthMin", mesh_size * 0.6)
        gmsh.option.setNumber("Mesh.CharacteristicLengthMax", mesh_size)
        gmsh.model.mesh.generate(3)

        node_tags, node_coords, _ = gmsh.model.mesh.getNodes()
        coords = node_coords.reshape(-1, 3)
        tag_to_idx = {tag: idx for idx, tag in enumerate(node_tags)}

        elem_types, _, elem_node_tags = gmsh.model.mesh.getElements(dim=3)
        tet_idx = list(elem_types).index(4)
        tets_raw = elem_node_tags[tet_idx].reshape(-1, 4)
        tets = np.vectorize(tag_to_idx.get)(tets_raw)
    finally:
        gmsh.finalize()

    # 2. Quadratic FEA solve
    mesh = MeshTet(coords.T, tets.T)
    basis = Basis(mesh, ElementVector(ElementTetP2()))
    lam, mu = lame_parameters(mat["E_mpa"], mat["nu"])
    K = asm(linear_elasticity(lam, mu), basis)

    fixed_dofs = basis.get_dofs(lambda x: np.isclose(x[2], leg_height, atol=1e-2)).all()
    load_dofs = basis.get_dofs(
        lambda x: (x[0] >= leg_length - 10.0) & np.isclose(x[2], thickness, atol=1e-2)
    ).nodal["u^3"]

    F = np.zeros(basis.N)
    F[load_dofs] = float(load["force_z_n"]) / len(load_dofs)

    K_bc, F_bc = enforce(K, F, D=fixed_dofs)
    u = solve(K_bc, F_bc)

    # 3. Stress tensor & scalar von Mises
    u_grad = basis.interpolate(u).grad
    eps = 0.5 * (u_grad + np.swapaxes(u_grad, 0, 1))
    trace_eps = np.trace(eps, axis1=0, axis2=1)
    eye = np.eye(3)[:, :, None, None]
    sigma = lam * trace_eps[None, None, :, :] * eye + 2.0 * mu * eps

    sigma_elem = sigma.mean(axis=-1)
    s11, s22, s33 = sigma_elem[0, 0], sigma_elem[1, 1], sigma_elem[2, 2]
    s12, s23, s13 = sigma_elem[0, 1], sigma_elem[1, 2], sigma_elem[0, 2]

    von_mises = np.sqrt(
        0.5 * ((s11 - s22) ** 2 + (s22 - s33) ** 2 + (s33 - s11) ** 2)
        + 3.0 * (s12**2 + s23**2 + s13**2)
    )

    # 4. Spatial Region Diagnostics (so the AI knows WHERE peak stress is!)
    centroids = coords[tets].mean(axis=1)
    fillet_mask = (
        (centroids[:, 0] >= thickness - 2.0)
        & (centroids[:, 0] <= thickness + 18.0)
        & (centroids[:, 2] >= thickness - 2.0)
        & (centroids[:, 2] <= thickness + 18.0)
    )
    pocket_x = thickness + (leg_length - thickness) * 0.52
    pocket_mask = (centroids[:, 0] >= pocket_x - 22.0) & (centroids[:, 0] <= pocket_x + 22.0) & (centroids[:, 2] <= thickness + 1.0)

    fillet_stress = float(np.max(von_mises[fillet_mask])) if np.any(fillet_mask) else 0.0
    pocket_stress = float(np.max(von_mises[pocket_mask])) if np.any(pocket_mask) else 0.0
    global_max_vm = float(np.max(von_mises))
    max_disp = float(np.max(np.linalg.norm(u[basis.nodal_dofs].T, axis=1)))
    fos = mat["yield_strength_mpa"] / global_max_vm

    # 5. Fatigue & Paris' Law Life Analysis
    life = compute_fatigue_and_paris_life(global_max_vm, mat)

    # 6. Off-screen 3D Stress Snapshot
    if screenshot_path:
        n_tets = tets.shape[0]
        cells = np.hstack([np.full((n_tets, 1), 4), tets]).ravel()
        cell_types = np.full(n_tets, pv.CellType.TETRA, dtype=np.uint8)
        grid = pv.UnstructuredGrid(cells, cell_types, coords)
        grid.cell_data["von_Mises_MPa"] = von_mises
        grid.point_data["Displacement_mm"] = u[basis.nodal_dofs].T
        warped = grid.warp_by_vector("Displacement_mm", factor=25.0)

        plotter = pv.Plotter(off_screen=True)
        plotter.add_mesh(warped, scalars="von_Mises_MPa", cmap="jet", show_edges=True, line_width=0.2)
        plotter.add_text(
            f"Max VM: {global_max_vm:.1f} MPa | FoS: {fos:.2f} | Life: {life['total_life_cycles']:,} cyc",
            position="upper_left",
            font_size=10,
        )
        plotter.view_isometric()
        plotter.screenshot(screenshot_path)
        plotter.close()

    return {
        "global_max_vm_mpa": round(global_max_vm, 2),
        "fillet_zone_vm_mpa": round(fillet_stress, 2),
        "pocket_zone_vm_mpa": round(pocket_stress, 2),
        "max_deflection_mm": round(max_disp, 3),
        "static_fos": round(fos, 2),
        **life,
    }