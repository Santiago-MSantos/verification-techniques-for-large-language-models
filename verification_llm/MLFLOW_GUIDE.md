# MLFlow Integration Guide

## Overview

This project uses **MLFlow** for comprehensive experiment tracking and management. All MLFlow data (database, metrics, parameters, and artifacts) is stored locally in the repository under the `mlflow_data/` directory, making it easy to version control and share experiments.

## What Gets Tracked

### Parameters
For each experiment run, MLFlow logs:
- `top_k`: Top-K sampling parameter
- `top_p`: Top-P (nucleus) sampling parameter  
- `temperature`: Temperature for sampling
- `epsilon`: Epsilon value for PAC learning
- `delta`: Delta value for PAC learning
- `check_eos`: Whether EOS tokens are checked
- `max_states`: Maximum number of states allowed
- `run_number`: Execution number (for repeated runs)
- `guide_type`: Type of guide (scientific_notation, simple_notation, etc.)
- `prompt`: Prompt used (if any)
- `model_id`: Model identifier

### Tags
Each run is tagged for easy filtering:
- `batch_id`: Timestamp of the experiment batch (to group runs from same session)
- `guide_type`: Type of guide used (e.g., "simple_notation", "scientific_notation")
- `experiment_config`: Name of the experiment configuration from your config file
- `model_id`: Full model identifier (e.g., "Qwen/Qwen3-4B")

### Metrics
For each run, MLFlow tracks:
- `extracted_number_states`: Number of states in the learned DFA
- `equivalence_query_count`: Number of equivalence queries made
- `membership_query_count`: Number of membership queries made
- `learning_time_seconds`: Total time taken for learning
- `stopped_by_bound`: Whether learning was stopped by state bound (0 or 1)

### Artifacts
MLFlow stores:
- **Learned DFA files** (`.dot` format) in `learned_dfa/` artifact path
- **Batch CSV file** containing all runs from the experiment session in `batch_csv/`

All artifacts are stored in `mlflow_data/artifacts/` directory within the repository.

## Directory Structure

```
experiments_2026/
├── mlflow_data/                     # MLFlow data directory
│   ├── mlflow.db                    # SQLite database (tracking data)
│   └── artifacts/                   # Experiment artifacts
│       ├── <run_id>/                # Each run's artifacts
│       │   ├── learned_dfa/         # DFA files
│       │   └── batch_results/       # CSV results
└── experiments/                     # Traditional CSV results (still maintained)
```

The SQLite database (`mlflow.db`) stores all tracking information including:
- Experiment metadata
- Run parameters and metrics
- Run status and timing
- Artifact locations

## Using MLFlow

### Running Experiments

Everything is already integrated! Just run experiments:

```bash
python main_experiments.py
```

The TUI will launch, and when you run an experiment, it will automatically:
1. Set up MLFlow tracking 
2. Create/use an experiment in MLFlow
3. Log all parameters, metrics, and artifacts
4. Save traditional CSV files (for backward compatibility)

### Viewing Experiments

Start the MLFlow UI to explore your experiments:

```bash
./start_mlflow_ui.sh
```

Or manually:

```bash
mlflow ui --backend-store-uri sqlite:///$(pwd)/mlflow_data/mlflow.db --default-artifact-root $(pwd)/mlflow_data/artifacts
```

Then open your browser to `http://127.0.0.1:5000`

The UI allows you to:
- **Compare runs** side-by-side
- **Visualize metrics** across different parameter combinations
- **Download artifacts** (DFA files, CSV files)
- **Search and filter** runs by parameters or tags
- **Group runs** by batch_id tag to see runs from the same session
- **Create charts** and export results

**Tips for the UI:**
- **Select experiment**: Choose "model_Qwen3-4B" to see all runs for that model
- **Filter by parameters**: `params.top_k = '10'` or `params.guide_type = 'simple_notation'`
- **Filter by tags**: `tags.guide_type = 'simple_notation'` or `tags.batch_id = '20260225_143022'`
- **Combine filters**: `params.top_k = '10' and tags.guide_type = 'simple_notation'`
- **Click column headers** to sort runs
- **Select multiple runs** (checkbox) to compare them side-by-side
- **Click "+"** next to a run to see its parameters, metrics, and artifacts

### Common Search Queries

**In the MLFlow UI search bar:**
- Find all simple_notation runs: `tags.guide_type = 'simple_notation'`
- Find runs with top_k=10: `params.top_k = '10'`  
- Find runs from a specific batch: `tags.batch_id = '20260226_091500'`
- Find runs from a config: `tags.experiment_config = 'qwen_4b_baseline'`
- Combine conditions: `params.top_k = '10' and tags.guide_type = 'scientific_notation'`

### Querying Experiments Programmatically

You can query MLFlow data using Python. Since runs are grouped by model, you can easily search across configurations:

```python
import mlflow
from mlflow_config import setup_mlflow

# Setup MLFlow
setup_mlflow()

# Get all runs for a specific model (searches across all configurations)
experiment = mlflow.get_experiment_by_name("model_Qwen3-4B")
runs = mlflow.search_runs(
    experiment_ids=[experiment.experiment_id],
    filter_string="params.top_k = '10'",
    order_by=["metrics.learning_time_seconds ASC"]
)

print(runs[['params.top_k', 'metrics.extracted_number_states', 'metrics.learning_time_seconds']])

# Filter by guide_type to compare different guides for the same model
simple_notation_runs = mlflow.search_runs(
    experiment_ids=[experiment.experiment_id],
    filter_string="tags.guide_type = 'simple_notation'"
)

scientific_notation_runs = mlflow.search_runs(
    experiment_ids=[experiment.experiment_id],
    filter_string="tags.guide_type = 'scientific_notation'"
)

# Filter by batch_id tag to get runs from specific session
runs_from_batch = mlflow.search_runs(
    experiment_ids=[experiment.experiment_id],
    filter_string="tags.batch_id = '20260225_143022'"
)

# Search across ALL experiments (all models)
all_experiments = mlflow.search_experiments()
all_exp_ids = [exp.experiment_id for exp in all_experiments]
all_runs = mlflow.search_runs(
    experiment_ids=all_exp_ids,
    filter_string="params.guide_type = 'simple_notation' and params.top_k = '10'"
)
```

### Comparing Parameter Combinations

In a Jupyter notebook:

```python
import mlflow
import pandas as pd
from mlflow_config import setup_mlflow

setup_mlflow()

# Get all runs for a specific model
experiment = mlflow.get_experiment_by_name("model_Qwen3-4B")
runs_df = mlflow.search_runs(experiment_ids=[experiment.experiment_id])

# Analyze results - compare different guide types
avg_states_by_guide = runs_df.groupby('tags.guide_type')['metrics.extracted_number_states'].mean()
print("Average states by guide type:")
print(avg_states_by_guide)

# Compare top_k values
avg_time_by_topk = runs_df.groupby('params.top_k')['metrics.learning_time_seconds'].mean()
print("\nAverage time by top_k:")
print(avg_time_by_topk)
```

# Analyze results
avg_states_by_topk = runs_df.groupby('params.top_k')['metrics.extracted_number_states'].mean()
print(avg_states_by_topk)
```

## Version Control

The `mlflow_data/` directory is **included in version control**, allowing you to:
- Track experiment history over time
- Share results with collaborators
- Reproduce experiments from any commit
- Compare results across git branches

### What to Commit

**Always commit:**
- `mlflow_data/mlflow.db` - The SQLite database with all tracking data
- `mlflow_data/artifacts/` - Experiment artifacts (DFA files, CSVs)

### .gitignore Considerations

The `mlflow_data/` directory should NOT be in `.gitignore`. However, if the directory becomes too large, consider:

1. **Selective commits**: Only commit important experiments
2. **Git LFS**: Use Git Large File Storage for large artifacts
   ```bash
   git lfs track "mlflow_data/artifacts/**/*.dot"
   git lfs track "mlflow_data/mlflow.db"
   ```
3. **Archiving**: Move old experiments to a separate archive repository
4. **Database optimization**: Periodically vacuum the SQLite database
   ```bash
   sqlite3 mlflow_data/mlflow.db "VACUUM;"
   ```

## Best Practices

1. **Naming Experiments**: Use descriptive names in your experiment configs (e.g., `qwen_4b_scientific_notation_baseline`)

2. **Tagging Runs**: You can add tags to runs for better organization:
   ```python
   mlflow.set_tag("phase", "initial_exploration")
   mlflow.set_tag("goal", "find_optimal_topk")
   ```

3. **Documentation**: Add notes to runs via the MLFlow UI to document insights

4. **Regular Commits**: Commit `mlruns/` regularly to preserve experiment history

5. **Cleanup**: Periodically delete failed or irrelevant runs using the MLFlow UI

## Troubleshooting

### "No such experiment" error
Make sure MLFlow is properly initialized by calling `setup_mlflow()` before accessing experiments.

### Can't see experiments in UI
Verify the tracking URI:
```bash
mlflow ui --backend-store-uri sqlite:///$(pwd)/mlflow_data/mlflow.db --default-artifact-root $(pwd)/mlflow_data/artifacts
```

### Database locked error
If you get "database is locked" errors, make sure you're not running multiple MLFlow processes accessing the same database simultaneously.

### Large repository size
Consider using Git LFS or archiving old experiments:
```bash
git lfs track "mlflow_data/**/*.dot"
git lfs track "mlflow_data/mlflow.db"
```

## Additional Resources

- [MLFlow Documentation](https://mlflow.org/docs/latest/index.html)
- [MLFlow Tracking API](https://mlflow.org/docs/latest/tracking.html)
- [MLFlow UI Guide](https://mlflow.org/docs/latest/tracking.html#tracking-ui)
