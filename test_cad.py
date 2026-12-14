from build123d import (
    BuildPart,
    BuildSketch,
    BuildLine,
    Polyline,
    Plane,
    make_face,
    extrude,
    fillet,
    export_step,
)

def build_l_bracket(
    leg_height: float = 100.0,   # mm
    leg_length: float = 100.0,   # mm
    thickness: float = 12.0,     # mm
    width: float = 40.0,         # mm
    inner_fillet: float = 6.0,   # mm
):
    # 1. Build the 3D solid part
    with BuildPart() as bracket:
        # 2. Create a 2D face on the XZ plane from a closed 1D polyline
        with BuildSketch(Plane.XZ):
            with BuildLine():
                points = [
                    (0.0, 0.0),
                    (leg_length, 0.0),
                    (leg_length, thickness),
                    (thickness, thickness),
                    (thickness, leg_height),
                    (0.0, leg_height),
                    (0.0, 0.0),
                ]
                Polyline(points)
            make_face()
        
        # 3. Extrude the 2D profile into 3D along the Y-axis
        extrude(amount=width / 2.0, both=True)

        # 4. Find the sharp inner corner edge and round it (fillet)
        inner_edges = bracket.edges().filter_by(
            lambda edge: abs(edge.center().X - thickness) < 1e-2
            and abs(edge.center().Z - thickness) < 1e-2
        )
        if inner_edges and inner_fillet > 0:
            fillet(inner_edges, radius=inner_fillet)

    # Export to an industry-standard STEP file
    export_step(bracket.part, "l_bracket.step")
    
    # Calculate mass assuming Aluminum 6061-T6 (density = 2.70 g/cm^3 = 2.70e-6 kg/mm^3)
    volume_mm3 = bracket.part.volume
    mass_kg = volume_mm3 * 2.70e-6
    print(f"CAD generated successfully! Volume: {volume_mm3:.1f} mm³ | Mass: {mass_kg:.4f} kg")

if __name__ == "__main__":
    build_l_bracket()