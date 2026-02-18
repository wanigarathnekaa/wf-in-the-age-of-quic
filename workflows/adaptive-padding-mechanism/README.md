# Adaptive Padding Mechanism Workflow

## Overview

This workflow evaluates the effectiveness of different adaptive padding defense mechanisms against website fingerprinting attacks in QUIC. It measures the trade-off between privacy (padding overhead) and attack accuracy.

## Workflow Structure

```
adaptive-padding-mechanism/
├── Snakefile                 # Main workflow orchestration
├── config/
│   └── config.yaml          # Configuration parameters
├── scripts/
│   ├── apply-adaptive-padding    # Apply padding strategies
│   ├── aggregate-results         # Aggregate classifier results
│   ├── split-traces              # Generate train/test splits
│   └── generate-defense-report   # Generate summary report
├── notebooks/
│   ├── padding-comparison-prcurve.ipynb      # PR curve analysis
│   └── padding-overhead-analysis.ipynb       # Overhead vs accuracy trade-off
└── results/
    ├── features-{strategy}-{overhead}.hdf    # Extracted features
    ├── {strategy}/
    │   └── predictions-{overhead}-{rep}.csv  # Classifier predictions
    └── plots/
        ├── padding-vs-accuracy-pr.pgf        # PR curves comparison
        └── padding-overhead-analysis.pgf     # Overhead analysis plot
```

## Padding Strategies

### 1. **Constant Padding**
- Pads all packets to a fixed size based on overhead parameter
- Simple and deterministic
- **Use case**: Baseline defense with predictable overhead

### 2. **Adaptive Padding**
- Adapts padding size based on packet size distribution
- Uses size-based buckets (25th, 50th, 75th, 100th percentiles)
- **Use case**: Balance between privacy and traffic analysis resilience

### 3. **Burst Padding**
- Targets burst patterns in packet sequences
- Applies stronger padding during detected burst regions
- **Use case**: Counter burst-based WF attacks

## Configuration Parameters

Key parameters in `config/config.yaml`:

```yaml
# Padding strategies to evaluate
padding_strategies: [constant, adaptive, burst]

# Target overhead percentages (relative to original traffic)
padding_overheads: [5, 10, 25, 50, 100]

# Classifier and computational resources
classifiers: ["dfnet"]
n_gpus: {dfnet: 1}
n_threads: {dfnet: 2}

# Number of repetitions for statistical significance
n_repetitions: 10
```

## Execution Pipeline

### Step 1: Data Preparation
```
select_traces → apply_padding → extract_padded_features → split_traces
```

### Step 2: Classifier Evaluation
```
For each (strategy, overhead, repetition):
    Load padded features
    Load train/test split
    Train DFNet classifier
    Generate predictions
    → single_classifier_result
```

### Step 3: Aggregation & Analysis
```
Aggregate predictions across repetitions
    → classifier_results
    
Generate analysis plots:
    → padding_pr_curve (PR curves per strategy)
    → overhead_analysis (Overhead vs accuracy trade-off)
    → defense_effectiveness_report (Summary report)
```

## Running the Workflow

### Full execution:
```bash
cd workflows/adaptive-padding-mechanism
snakemake --cores 8 --use-conda
```

### Dry run:
```bash
snakemake -n
```

### Specific rule:
```bash
snakemake padding_pr_curve
```

## Output Interpretation

### Accuracy vs Overhead Trade-off
- **Baseline (0% overhead)**: Original WF attack success rate
- **Higher overhead**: More padding → lower attack accuracy
- **Optimal overhead**: Minimum padding for acceptable privacy

### Strategy Comparison
- **Constant**: Predictable but uniform overhead
- **Adaptive**: Better privacy-performance trade-off
- **Burst**: Effective against burst-pattern analysis

## Key Findings Template

The analysis determines:
1. **Minimum overhead required** for 50% attack accuracy reduction
2. **Padding cost** (network overhead) per privacy unit
3. **Strategy ranking** by defense effectiveness
4. **Robustness** of each strategy against different classifiers

## Integration with Other Workflows

- **Input**: Traces from `fetch-any-quic/results/traces/monitored-traces.hdf`
- **Shared**: Uses `common/scripts/evaluate-classifier` and `common/scripts/extract-features`
- **Comparison**: Results comparable with `removing-control-packets/` defense analysis

## References

This workflow evaluates defenses against:
- DeepFingerprinting (DFNet) attacks
- Website fingerprinting in QUIC
- Adaptive padding mechanisms for privacy

## Contact

For questions or modifications, refer to the main project README.
