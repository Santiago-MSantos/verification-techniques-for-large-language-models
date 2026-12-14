# verification_llm

Tools and experiments for learning finite-state models of constrained LLM behavior, built on pyModelExtractor.

- `learners/`: Batched L* learning and observation tables.
- `wrappers/`: GPT and Qwen model adapters.
- `src/`: PAC comparison, automata guides, and supporting utilities.
- `experiments/` and `notebooks/`: Experiment execution, profiling, and analysis, with MLflow tracking.

## Run experiments

From this folder, with Python 3.10, uv, and a CUDA-capable GPU:

```bash
uv sync
uv run python main_experiments.py
```

The terminal interface lets you select and configure experiments from `experiment_configs.yaml`.
