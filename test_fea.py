import numpy as np
import gmsh
import pyvista as pv
from skfem import (
    MeshTet,
    ElementTetP2,
    ElementVector,
    Basis,
    asm,
    enforce,
    solve,
)
from skfem.models.elasticity import linear_elasticity, lame_parameters


def run_fea_and_visualize(
    step_file: str = "l_bracket.step",
    leg_height: float = 100.0,
    leg_length: float = 100.0,
    thickness: float = 12.0,
    force_z: float = -1500.0,
    E: float = 68900.0,
    nu: float = 0.33,
    mesh_size: float = 5.0,
):
    # --- PART 1: MESHING WITH GMSH (LINEAR BASE MESH) ---
    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 0)
    gmsh.model.add("bracket_fea")

    try:
        gmsh.model.occ.importShapes(step_file)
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

    # --- PART 2: QUADRATIC FINITE ELEMENT SOLVE (ElementTetP2) ---
    mesh = MeshTet(coords.T, tets.T)
    # ElementTetP2 automatically adds mid-edge nodes for accurate bending stress!
    basis = Basis(mesh, ElementVector(ElementTetP2()))
    print(f"Quadratic FEA Model: {tets.shape[0]} elements | {basis.N} Degrees of Freedom")

    lam, mu = lame_parameters(E, nu)
    K = asm(linear_elasticity(lam, mu), basis)

    # Identify DOFs at fixed wall (Z == leg_height) and tip load (X >= leg_length - 10, Z == thickness)
    dof_locs = basis.doflocs  # shape: (3, basis.N)
    
    # Fixed support: Z == leg_height
    fixed_dofs = basis.get_dofs(lambda x: np.isclose(x[2], leg_height, atol=1e-2)).all()

    # Loaded nodes on top face near tip (only Z-direction DOFs, index 2)
    load_dofs = basis.get_dofs(
        lambda x: (x[0] >= leg_length - 10.0) & np.isclose(x[2], thickness, atol=1e-2)
    ).nodal["u^3"]

    F = np.zeros(basis.N)
    F[load_dofs] = force_z / len(load_dofs)

    K_bc, F_bc = enforce(K, F, D=fixed_dofs)
    u = solve(K_bc, F_bc)

    # --- PART 3: VON MISES STRESS CALCULATION ---
    u_grad = basis.interpolate(u).grad
    eps = 0.5 * (u_grad + np.swapaxes(u_grad, 0, 1))
    trace_eps = np.trace(eps, axis1=0, axis2=1)
    eye = np.eye(3)[:, :, None, None]
    sigma = lam * trace_eps[None, None, :, :] * eye + 2.0 * mu * eps

    # Average over quadrature points per element
    sigma_elem = sigma.mean(axis=-1)
    s11, s22, s33 = sigma_elem[0, 0], sigma_elem[1, 1], sigma_elem[2, 2]
    s12, s23, s13 = sigma_elem[0, 1], sigma_elem[1, 2], sigma_elem[0, 2]

    von_mises = np.sqrt(
        0.5 * ((s11 - s22) ** 2 + (s22 - s33) ** 2 + (s33 - s11) ** 2)
        + 3.0 * (s12**2 + s23**2 + s13**2)
    )

    # Separate Fillet Region Stress vs. Global Stress
    elem_centroids = coords[tets].mean(axis=1)  # (N_tets, 3)
    in_fillet_zone = (
        (elem_centroids[:, 0] >= thickness - 2.0)
        & (elem_centroids[:, 0] <= thickness + 15.0)
        & (elem_centroids[:, 2] >= thickness - 2.0)
        & (elem_centroids[:, 2] <= thickness + 15.0)
    )
    fillet_max_vm = float(np.max(von_mises[in_fillet_zone]))
    global_max_vm = float(np.max(von_mises))
    max_disp = float(np.max(np.linalg.norm(u[basis.nodal_dofs].T, axis=1)))
    yield_strength = 276.0

    print(f"Max Tip Deflection:      {max_disp:.3f} mm")
    print(f"Inner Fillet Max Stress: {fillet_max_vm:.2f} MPa")
    print(f"Global Max Stress:       {global_max_vm:.2f} MPa")
    print(f"Factor of Safety:        {yield_strength / global_max_vm:.2f}")

    # --- PART 4: 3D INTERACTIVE HEATMAP WITH PYVISTA ---
    # Build VTK UnstructuredGrid (Cell type 10 = VTK_TETRA)
    n_tets = tets.shape[0]
    cells = np.hstack([np.full((n_tets, 1), 4), tets]).ravel()
    cell_types = np.full(n_tets, pv.CellType.TETRA, dtype=np.uint8)
    grid = pv.UnstructuredGrid(cells, cell_types, coords)

    # Attach von Mises stress (MPa) to each element and exaggerated displacement (20x) to nodes
    grid.cell_data["von_Mises_MPa"] = von_mises
    corner_disp = u[basis.nodal_dofs].T  # (N_nodes, 3)
    grid.point_data["Displacement_mm"] = corner_disp

    # Warp geometry by 25x displacement so bending is visually obvious
    warped = grid.warp_by_vector("Displacement_mm", factor=25.0)

    plotter = pv.Plotter()
    plotter.add_mesh(
        warped,
        scalars="von_Mises_MPa",
        cmap="jet",
        show_edges=True,
        edge_color="black",
        line_width=0.3,
        scalar_bar_args={"title": "von Mises Stress (MPa)"},
    )
    plotter.add_text(
        f"Max Stress: {global_max_vm:.1f} MPa | FoS: {yield_strength / global_max_vm:.2f} (25x Deformed)",
        position="upper_left",
        font_size=11,
    )
    plotter.view_isometric()
    plotter.show(screenshot="fea_stress_map.png")


if __name__ == "__main__":
    run_fea_and_visualize()