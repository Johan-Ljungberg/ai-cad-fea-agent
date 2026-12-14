# Closed-Loop AI-CAD & FEA Structural Optimization Agent

An autonomous, 100% Python engineering optimization pipeline that couples parametric 3D CAD generation (**build123d**), automated tetrahedral meshing (**Gmsh**), quadratic 3D linear elastic Finite Element Analysis (**scikit-fem**), and damage-tolerant fracture mechanics (**Basquin S-N + Paris' Law**) with an LLM reasoning loop (**Google Gemini**).

## Architecture

1. **Parametric B-Rep Geometry (`src/cad/bracket.py`):** Generates 3D STEP geometry from design variables (`thickness`, `width`, `inner_fillet`, `pocket_radius`) with topological edge filtering and geometric validity guards.
2. **Automated Quadratic FEA & Life Solver (`src/fea/solver.py`):**
   - Meshes STEP solids via Gmsh and solves $K\mathbf{u} = \mathbf{f}$ using 10-node quadratic tetrahedra (`ElementTetP2`).
   - Extracts localized stress concentrations (`fillet_zone_vm_mpa` vs. `pocket_zone_vm_mpa`) so the agent can diagnose *where* peak stress occurs.
   - Evaluates cyclic crack initiation life (Goodman + Basquin) and damage-tolerant crack propagation life via **Paris' Law** ($\frac{da}{dN} = C(\Delta K)^m$).
3. **Closed-Loop LLM Optimizer (`src/agent/optimizer.py`):** Uses structured Pydantic schemas to enforce physically reasoned design updates that minimize mass while satisfying static Factor of Safety and fatigue crack-growth targets.

## Setup & Usage

```bash
# 1. Create and activate virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Install dependencies
pip install -r requirements.txt

# 3. Configure API key
echo GEMINI_API_KEY=your_api_key_here > .env

# 4. Run closed-loop structural optimization
python main.py

# 5. Generate convergence plots
python -m src.utils.plot_convergence