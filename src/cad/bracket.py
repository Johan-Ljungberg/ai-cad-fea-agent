from build123d import (
    BuildPart,
    BuildSketch,
    BuildLine,
    Polyline,
    Plane,
    Circle,
    Locations,
    Mode,
    make_face,
    extrude,
    fillet,
    export_step,
)


def generate_bracket_cad(params: dict, step_path: str, density_kg_mm3: float) -> dict:
    """Builds a parametric 3D L-bracket with a stress-relief fillet and lightening pocket."""
    leg_height = float(params["leg_height"])
    leg_length = float(params["leg_length"])
    thickness = float(params["thickness"])
    width = float(params["width"])
    inner_fillet = float(params["inner_fillet"])
    pocket_radius = float(params["pocket_radius"])

    # Geometric safety guards so fillet/pocket never violate solid topology
    max_safe_fillet = min(leg_height - thickness, leg_length - thickness) * 0.45
    inner_fillet = min(inner_fillet, max_safe_fillet)

    with BuildPart() as bracket:
        # 1. Base L-profile on XZ plane
        with BuildSketch(Plane.XZ):
            with BuildLine():
                pts = [
                    (0.0, 0.0),
                    (leg_length, 0.0),
                    (leg_length, thickness),
                    (thickness, thickness),
                    (thickness, leg_height),
                    (0.0, leg_height),
                    (0.0, 0.0),
                ]
                Polyline(pts)
            make_face()
        extrude(amount=width / 2.0, both=True)

        # 2. Inner corner fillet (primary stress concentration relief)
        inner_edges = bracket.edges().filter_by(
            lambda e: abs(e.center().X - thickness) < 1e-2
            and abs(e.center().Z - thickness) < 1e-2
        )
        if inner_edges and inner_fillet > 0.5:
            fillet(inner_edges, radius=inner_fillet)

        # 3. Circular lightening pocket in the middle of the horizontal leg
        pocket_center_x = thickness + (leg_length - thickness) * 0.52
        max_safe_pocket = min(width * 0.38, (leg_length - thickness) * 0.30)
        safe_pocket_r = min(pocket_radius, max_safe_pocket)

        if safe_pocket_r > 1.5:
            with BuildSketch(Plane.XY.offset(thickness)):
                with Locations((pocket_center_x, 0.0)):
                    Circle(radius=safe_pocket_r)
            extrude(amount=-thickness * 2.0, mode=Mode.SUBTRACT)

    export_step(bracket.part, step_path)
    volume_mm3 = float(bracket.part.volume)
    mass_kg = volume_mm3 * density_kg_mm3

    return {
        "volume_mm3": round(volume_mm3, 2),
        "mass_kg": round(mass_kg, 4),
        "applied_inner_fillet": round(inner_fillet, 2),
        "applied_pocket_radius": round(safe_pocket_r if safe_pocket_r > 1.5 else 0.0, 2),
    }