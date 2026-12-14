from src.agent.optimizer import run_closed_loop_optimization

if __name__ == "__main__":
    run_closed_loop_optimization(config_path="configs/bracket_design.yaml", max_iterations=8)