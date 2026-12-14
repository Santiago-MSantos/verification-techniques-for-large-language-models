# Experiment TUI Usage Guide

This document explains how to use the Text User Interface (TUI) for managing and running experiments.

## Overview

The TUI provides an interactive way to:
- Browse predefined experiment configurations
- Edit existing configurations  
- Create new experiments
- Run experiments with custom parameters

## Installation

First, install the required dependencies:

```bash
pip install -e .
```

This will install `textual` and `pyyaml` along with other dependencies.

## Running the TUI

Simply run the main script:

```bash
python main-experiments-on-simple-notation.py
```

## TUI Features

### Main Screen

The main screen displays all available experiments from `experiment_configs.yaml`:

- **Experiment List**: Shows each experiment with:
  - Name (in brackets)
  - Description
  - Key parameters (Model, Top-K values, ε/δ values, number of runs)
  - Edit and Run buttons for each experiment

### Keyboard Shortcuts

- `q` - Quit the application
- `n` - Create a new experiment
- `e` - Edit selected experiment (first in list by default)
- `r` - Run selected experiment (first in list by default)

### Editing Experiments

When you click "Edit" or create a new experiment, you'll see a form with:

1. **Model ID**: The Hugging Face model identifier (e.g., `Qwen/Qwen3-4B`)
2. **Description**: Brief description of what the experiment does
3. **Guide Type**: Type of WFA guide (`scientific_notation` or `simple_notation`)
4. **Top K Values**: Comma-separated list of top-k sampling values (e.g., `10,20,40,60`)
5. **Epsilon/Delta Values**: Comma-separated list of epsilon/delta values (e.g., `0.001,0.0001`)
6. **Number of Executions**: How many times to run each configuration
7. **Result Path**: Directory where results will be saved
8. **Prompt**: Optional prompt to guide the model (leave empty for None)

### Buttons in Edit Screen

- **Save & Run**: Save changes and immediately run the experiment
- **Save**: Save changes to config file and return to main screen
- **Cancel**: Discard changes and return to main screen
- **ESC key**: Same as Cancel

### Running Experiments

When you run an experiment:
1. The TUI exits completely (no performance impact)
2. The model is loaded
3. The experiment runs with your configured parameters
4. Results are saved to the specified result path

## Configuration File

Experiments are stored in `experiment_configs.yaml`. You can:
- Manually edit this file to add/modify experiments
- Use the TUI to create/edit experiments (changes are saved back to the file)

### Example Configuration

```yaml
experiments:
  my_experiment:
    description: "Test experiment with custom parameters"
    model_id: "Qwen/Qwen3-4B"
    guide_type: "scientific_notation"
    top_k_values: [10, 20, 40]
    epsilon_delta_values: [0.001, 0.0001]
    number_of_executions: 3
    result_path: "./experiments/results_on_scientific_notation/qwen3_4B"
    prompt: "Generate a real number between 0 and 1 in scientific e notation. Only reply with the number."
```

## Tips

- **Quick Test**: Use the `quick_test` configuration for rapid iteration
- **Custom Experiments**: Create new experiments with the `n` key or "New Experiment" button
- **Batch Editing**: Edit the `experiment_configs.yaml` file directly for bulk changes
- **Result Organization**: Use descriptive experiment names and separate result paths

## Performance

The TUI is designed to have **zero performance impact** on experiments:
- The TUI runs only during configuration
- Once you select "Run", the TUI exits completely
- The experiment runs as a normal Python script
- No background processes or loops interfere with execution

## Troubleshooting

### TUI doesn't start
- Make sure `textual` is installed: `pip install textual`
- Check that `experiment_configs.yaml` exists and is valid YAML

### Changes not saved
- Ensure you click "Save" or "Save & Run", not "Cancel"
- Check file permissions for `experiment_configs.yaml`

### Experiment doesn't run
- Verify CUDA is available for GPU-based models
- Check that model_id is correct and accessible
- Ensure result_path directory is writable
