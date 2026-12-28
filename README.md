# Minimum-cost consensus, multiple rankings: Certifying pairwise preferences in group decision-making

This repository provides exact algorithms, benchmark instances and replication scripts for minimum-cost consensus and ranking certification. The algorithms find a minimum-cost plan that meets a prescribed consensus target and determine which pairwise preferences hold across **all** such plans.

[Reproduction guide](docs/REPRODUCTION.md) · [Data and notation](docs/DATA.md) · [Recorded optimization runs](reference/rq1/runs.csv) · [Kunshan inputs](study/candidate/data/kunshan_evaluations.csv)

## Reproduce the paper

Use 64-bit Python 3.12. From the repository root, create a virtual environment, activate it, and run the following commands.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python reproduce.py replay
```

In Windows PowerShell, use `.\.venv\Scripts\Activate.ps1` for the activation step. Once dependencies are installed, the analysis runs offline. Keep assertions enabled.

The first replay creates `build/replay/` locally. Open `tables/02_stability.csv` for the ranking results and `figures/kunshan_rankings.pdf` for the case. A successful run ends with `PASS replay` and writes `SUCCESS.json`. Repeated calls use new directories. Use `--out PATH` for a new or empty directory and `--exports` to add PNG and SVG figures.

Replay reconstructs the five figures and ten CSV exhibits from archived runs and input matrices. It recomputes optimization values, checks saved plans, and reconstructs the case analysis. It uses the recorded runtimes for the timing exhibits. Fresh measurements stay in separate directories.

## Run the solvers

| Command | Purpose |
| --- | --- |
| `python reproduce.py check` | Check release hashes with Python alone |
| `python reproduce.py smoke` | Solve nine timing tasks, three ranking queries and the Kunshan recommendation |
| `python reproduce.py design` | Regenerate the synthetic design and compare every matrix and protocol row |
| `python reproduce.py validate` | Compare exact methods with enumeration and run targeted regressions |
| `python reproduce.py rq1` | Remeasure optimization on the 810-task timing protocol |
| `python reproduce.py rq2` | Remeasure 594 certification queries with the prescribed controls and ablations |
| `python reproduce.py rq3` | Recompute ranking guarantees on 350 synthetic panels |
| `python reproduce.py rq4` | Evaluate feedback policies on the 150 base panels |
| `python reproduce.py case` | Solve the Kunshan case, including sensitivity and leave-one-out checks |

For a first inspection, use `smoke` and `replay`. The full timing experiments are substantially more expensive. Run them separately on an idle machine. The [guide](docs/REPRODUCTION.md) describes time limits, comparison rules and expected results.

## Where to look

- [Core algorithms](study/candidate/src) implement grade-boundary optimization, loss-based certification, weight-class certification and reference methods.
- [Timing](timing) contains the frozen optimization harness. Its copy of the solver preserves the code and cache policy used to collect the published timings.
- [Study](study) contains the synthetic design, experiment drivers, validation fixtures and the independent case driver.
- [Reference](reference) contains archived measurements, plans and case outputs. The [analysis](analysis) and [plotting](plots) scripts transform these into manuscript exhibits.
- [Checks](.github/workflows/verify.yml) run integrity checks, small fresh solves and replay on Linux.

## Interpretation

On 17 of 101 eligible base panels, a strict preference shared by all consensus-maximizing plans at minimum cost could reverse on another minimum-cost plan meeting the target. In Kunshan, hazard reporting remains first across all minimum-cost plans. The ranking below first place can change.

The project includes all 480 de-identified initial assessments for the Kunshan case in [kunshan_evaluations.csv](study/candidate/data/kunshan_evaluations.csv). No separate data download is needed. The [recommended revisions](reference/kunshan/kunshan_recommended_adjustments.csv) and subsequent scores are model outputs. See the [data notes](docs/DATA.md) for the coding scheme and study design.

## Citation and reuse

When reporting results from this package, cite the manuscript above and identify the version you used. The replication snapshot is tagged `v1.0.2`. If you use a different revision, record its commit hash.

| Material | License |
| --- | --- |
| Software and accompanying documentation | [MIT](LICENSES/MIT.txt) |
| Synthetic benchmark data and results | [CC BY 4.0](LICENSES/CC-BY-4.0.txt) |
| Kunshan expert assessments | [CC BY-NC 4.0](LICENSES/CC-BY-NC-4.0.txt) |

See [Licenses by component](LICENSE.md) for file coverage, attribution and reuse terms.
