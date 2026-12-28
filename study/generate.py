"""Entry points for fresh experiments in an isolated output directory."""
from benchmark import env_guard  # Set thread counts before importing NumPy.
from pathlib import Path
import sys

def main(stage, dest):
    env_guard.require_assertions_enabled()
    dest.mkdir(parents=True,exist_ok=False)
    if stage=='validate':
        from benchmark.runner_validation import run_validation_gate
        from benchmark.runner_rq3 import verify_zero_tie_operator_on_fixtures
        from benchmark.rq4_policies import verify_rq4_policies_on_small_enumeration
        run_validation_gate(results_dir=dest)
        sys.path.insert(0,str(env_guard.DEFAULT_CANDIDATE_DIR))
        import src
        verify_zero_tie_operator_on_fixtures(src,env_guard.DEFAULT_KIT_DIR)
        assert verify_rq4_policies_on_small_enumeration(src,env_guard.DEFAULT_KIT_DIR)==108
    else:
        from benchmark.runner_rq2 import run_rq2_experiments
        from benchmark.runner_rq3 import run_rq3_experiments
        from benchmark.runner_rq4 import run_rq4_experiments
        env_guard.collect_and_verify_environment(out_json=dest/'environment.json')
        runner={'rq2':run_rq2_experiments,'rq3':run_rq3_experiments,'rq4':run_rq4_experiments}
        runner[stage](results_dir=dest)
if __name__=='__main__':
    main(sys.argv[1],Path(sys.argv[2]).resolve())
