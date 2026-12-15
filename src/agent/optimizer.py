import os
import json
import time
import yaml
from dotenv import load_dotenv
from google import genai
from google.genai import types
from google.genai.errors import ServerError, ClientError

from src.cad.bracket import generate_bracket_cad
from src.fea.solver import evaluate_bracket_fea
from src.agent.prompts import DesignProposal, SYSTEM_PROMPT


CANDIDATE_MODELS = [
    "gemini-3.8-flash",
    "gemini-3.5-flash-lite",
    "gemini-3-flash-preview",
]


def clamp_to_bounds(params: dict, bounds: dict) -> dict:
    """Enforces hard geometric bounds from the YAML config."""
    clamped = dict(params)
    for key, (low, high) in bounds.items():
        clamped[key] = round(max(low, min(high, float(clamped[key]))), 2)
    return clamped


def call_agent_with_fallback(client: genai.Client, user_prompt: str) -> DesignProposal:
    """Calls Gemini with automatic retries and model fallback on 503 traffic spikes."""
    last_error = None
    for model_name in CANDIDATE_MODELS:
        for attempt in range(1, 4):
            try:
                response = client.models.generate_content(
                    model=model_name,
                    contents=user_prompt,
                    config=types.GenerateContentConfig(
                        system_instruction=SYSTEM_PROMPT,
                        response_mime_type="application/json",
                        response_schema=DesignProposal,
                        temperature=0.2,
                    ),
                )
                return DesignProposal.model_validate_json(response.text)
            except ServerError as e:
                last_error = e
                wait_sec = attempt * 4
                print(f"  [API Busy] {model_name} returned 503 (attempt {attempt}/3). Retrying in {wait_sec}s...")
                time.sleep(wait_sec)
            except ClientError as e:
                last_error = e
                if "NOT_FOUND" in str(e):
                    print(f"  [Model Fallback] {model_name} unavailable for this key, switching model...")
                    break
                raise
    raise RuntimeError(f"All candidate Gemini models failed after retries. Last error: {last_error}")


def run_closed_loop_optimization(config_path: str = "configs/bracket_design.yaml", max_iterations: int = 8):
    load_dotenv()
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise ValueError("Missing GEMINI_API_KEY in .env file!")

    client = genai.Client(api_key=api_key)

    with open(config_path, "r") as f:
        cfg = yaml.safe_load(f)

    targets = cfg["design_targets"]
    bounds = cfg["parameter_bounds"]
    current_params = dict(cfg["initial_parameters"])
    history = []

    os.makedirs("runs", exist_ok=True)

    for step in range(1, max_iterations + 1):
        print(f"\n{'='*60}")
        print(f"ITERATION {step} / {max_iterations}")
        print(f"{'='*60}")

        step_file = f"runs/iter_{step:02d}.step"
        png_file = f"runs/iter_{step:02d}_stress.png"

        # 1. Generate CAD & Evaluate FEA + Paris' Law
        cad_res = generate_bracket_cad(current_params, step_file, cfg["material"]["density_kg_mm3"])
        fea_res = evaluate_bracket_fea(step_file, current_params, cfg, screenshot_path=png_file)

        # Check constraint satisfaction
        fos_ok = fea_res["static_fos"] >= targets["min_static_fos"]
        life_ok = fea_res["propagation_cycles"] >= targets["min_propagation_cycles"]
        all_passed = fos_ok and life_ok

        record = {
            "iteration": step,
            "parameters": {
                "thickness": current_params["thickness"],
                "width": current_params["width"],
                "inner_fillet": cad_res["applied_inner_fillet"],
                "pocket_radius": cad_res["applied_pocket_radius"],
            },
            "mass_kg": cad_res["mass_kg"],
            "global_max_vm_mpa": fea_res["global_max_vm_mpa"],
            "fillet_zone_vm_mpa": fea_res["fillet_zone_vm_mpa"],
            "pocket_zone_vm_mpa": fea_res["pocket_zone_vm_mpa"],
            "static_fos": fea_res["static_fos"],
            "propagation_cycles": fea_res["propagation_cycles"],
            "constraints_satisfied": all_passed,
        }
        history.append(record)

        print(f"Params: {record['parameters']}")
        print(
            f"Mass: {record['mass_kg']:.4f} kg | Max Stress: {record['global_max_vm_mpa']} MPa "
            f"(Fillet: {record['fillet_zone_vm_mpa']}, Pocket: {record['pocket_zone_vm_mpa']})"
        )
        print(
            f"Static FoS: {record['static_fos']} (Target >= {targets['min_static_fos']}) | "
            f"Paris Life: {record['propagation_cycles']:,} cyc (Target >= {targets['min_propagation_cycles']:,})"
        )
        print(f"Status: {'PASSED ALL CONSTRAINTS' if all_passed else 'CONSTRAINT VIOLATION'}")

        if step == max_iterations:
            print("\nReached maximum iterations.")
            break

        # 2. Ask LLM Agent to reason about the physics and propose next geometry
        user_prompt = (
            f"Design Targets:\n{json.dumps(targets, indent=2)}\n\n"
            f"Parameter Bounds [min, max]:\n{json.dumps(bounds, indent=2)}\n\n"
            f"Optimization History So Far:\n{json.dumps(history, indent=2)}\n\n"
            "Analyze the latest FEA stress distribution, static FoS, and Paris' Law propagation cycles. "
            "Propose the next set of parameters to minimize mass while meeting all targets."
        )

        proposal = call_agent_with_fallback(client, user_prompt)
        print(f"\n[AI Engineer Reasoning]: {proposal.engineering_reasoning}")

        if proposal.converged and all_passed:
            print("\nAI Engineer declared convergence with all constraints satisfied!")
            break

        # Update parameters for next iteration
        next_params = dict(current_params)
        next_params["thickness"] = proposal.thickness
        next_params["width"] = proposal.width
        next_params["inner_fillet"] = proposal.inner_fillet
        next_params["pocket_radius"] = proposal.pocket_radius
        current_params = clamp_to_bounds(next_params, bounds)

    # Save complete optimization log
    with open("runs/optimization_history.json", "w") as f:
        json.dump(history, f, indent=2)
    print("\nSaved full optimization log, STEP models, and stress plots to runs/.")