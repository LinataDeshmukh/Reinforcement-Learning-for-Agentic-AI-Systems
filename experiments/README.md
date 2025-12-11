# Experiments and Analysis

This directory contains tools for running simulations, generating learning curves, and performing statistical analysis of the RL methods.

## Files

- **`simulator.py`**: Simple single-run simulator for quick learning curve generation
- **`analysis.py`**: Comprehensive statistical analysis with multiple runs, baseline comparisons, and convergence detection

## Quick Start

### Simple Learning Curve (Quick)

```bash
# Run a single simulation and plot learning curve
poetry run python experiments/simulator.py --episodes 500 --plot
```

This generates `experiments/figures/learning_curve.png` with:
- Raw reward values
- Smoothed moving average
- Convergence detection
- Reward distribution over time

### Comprehensive Statistical Analysis

```bash
# Run 10 simulations with baseline comparisons
poetry run python experiments/analysis.py --runs 10 --episodes 500 --steps 100 --baseline

# Custom configuration
poetry run python experiments/analysis.py --runs 20 --episodes 1000 --steps 50 --output experiments/my_results
```

This generates:
- **`learning_curves.png`**: Multi-panel visualization with:
  - Learning curve with confidence intervals
  - Convergence analysis
  - Accuracy over time
  - Rolling window analysis
  - Reward distribution comparisons
- **`analysis_report.txt`**: Statistical summary with:
  - Mean, std, median, quartiles
  - Baseline comparisons (t-tests, effect sizes)
  - Significance testing
- **`results.json`**: Raw numerical results

## Output Structure

```
experiments/
├── results/
│   ├── learning_curves.png      # Main visualization
│   ├── analysis_report.txt      # Statistical report
│   └── results.json             # Raw data
└── figures/
    └── learning_curve.png       # Simple plot (from simulator.py)
```

## Analysis Features

### Statistical Validation
- **Multiple runs**: Aggregate statistics across independent runs
- **Confidence intervals**: Show variability in learning
- **Baseline comparisons**: Compare against fixed difficulty strategies
- **Statistical tests**: T-tests, effect sizes (Cohen's d)
- **Significance testing**: p-values for improvement claims

### Convergence Analysis
- **Convergence detection**: Automatically detects when learning stabilizes
- **Exponential fitting**: Fits convergence curves
- **Phase analysis**: Compares early/mid/late learning phases

### Visualizations
- **Learning curves**: Reward and accuracy over episodes
- **Confidence bands**: Show uncertainty in estimates
- **Distribution plots**: Compare reward distributions over time
- **Baseline overlays**: Compare RL method vs. fixed strategies

## Baseline Strategies

The analysis includes comparisons against:
- **Fixed Medium**: Always selects medium difficulty
- **Fixed Easy**: Always selects easy difficulty
- **Fixed Hard**: Always selects hard difficulty
- **Random**: Randomly selects difficulty

## Interpreting Results

### Learning Curves
- **Steep initial slope**: Fast learning
- **Plateau**: Convergence reached
- **Narrow confidence bands**: Stable learning
- **Convergence point**: Episode where learning stabilizes

### Statistical Tests
- **p < 0.05**: Significant improvement over baseline
- **Cohen's d > 0.8**: Large effect size (substantial improvement)
- **Improvement %**: Percentage gain over baseline

### Convergence
- **Early convergence**: Good - learning efficiently
- **Late/no convergence**: May need more episodes or tuning

## Example Output

```
REINFORCEMENT LEARNING ANALYSIS REPORT
======================================================================

## Reward Statistics
----------------------------------------------------------------------
Mean Reward: 0.7234 ± 0.0845
Median Reward: 0.7198
Range: [0.5234, 0.8934]
IQR: [0.6845, 0.7623]

## Baseline Comparisons
----------------------------------------------------------------------

### vs Fixed Medium
  RL Method: 0.7234 ± 0.0845
  Baseline:  0.5543 ± 0.0123
  Improvement: +30.5%
  Cohen's d: 2.456 (large effect)
  T-test: t=6.234, p=0.0001 ***
  Significant: Yes (p < 0.05)
```

## Requirements

The analysis module requires:
- `numpy`: Numerical computations
- `matplotlib`: Plotting
- `scipy`: Statistical tests and curve fitting

Install with:
```bash
poetry install
```

## Customization

You can modify the analysis parameters:
- **n_runs**: Number of independent simulation runs (default: 10)
- **episodes_per_run**: Episodes per run (default: 500)
- **max_steps**: Steps per episode (default: 100)
- **window**: Convergence detection window (default: 50)
- **threshold**: Convergence threshold (default: 0.01)

Modify `analysis.py` to customize the analysis pipeline.

