from experiments.run_experiment import run_experiment, get_torch_model
from src import (
    get_simple_notation_wfa,
    get_simple_notation_alphabet,
    get_simple_notation_prefix_wfa
)
from src.wfa_notation_floating_point import get_scientific_notation_wfa
from experiment_tui import run_tui

if __name__ == '__main__':
    # Run the TUI to select/configure experiment
    print("Starting Experiment Configuration TUI...")
    print("=" * 60)
    
    selected_config = run_tui(config_file="experiment_configs.yaml")
    
    if selected_config is None:
        print("\nNo experiment selected. Exiting.")
        exit(0)
    
    # TUI has exited, now run the experiment with selected configuration
    print("\n" + "=" * 60)
    print(f'Running experiment: {selected_config.name}')
    print(f'Description: {selected_config.description}')
    print("=" * 60)
    
    # Load model and tokenizer
    print(f"\nLoading model: {selected_config.model_id}...")
    model, tokenizer = get_torch_model(model_id=selected_config.model_id)
    
    # Get the guide based on guide_type
    if selected_config.guide_type == "scientific_notation":
        print("\nSelected scientific notation guide.")
        guide = get_scientific_notation_wfa(terminal_symbol=tokenizer.eos_token)
    elif selected_config.guide_type == "simple_notation":
        print("\nSelected simple notation guide.")
        guide = get_simple_notation_wfa(terminal_symbol=tokenizer.eos_token)
    elif selected_config.guide_type == "simple_notation_prefix":
        print("\nSelected simple notation prefix guide.")
        guide = get_simple_notation_prefix_wfa(terminal_symbol=tokenizer.eos_token)
    else:
        print(f"Warning: Unknown guide type '{selected_config.guide_type}', using scientific_notation")
        guide = get_scientific_notation_wfa(terminal_symbol=tokenizer.eos_token)

    # Use guide states as max_states if not specified in config
    if selected_config.max_states is None:
        selected_config.max_states = len(guide.weighted_states)
        print(f"\nMax states not specified in config, using number of guide states: {selected_config.max_states}")
    
    # Run the experiment
    print(f"\nStarting experiment with:")
    print(f"  Top-K values: {selected_config.top_k_values}")
    print(f"  Top-P values: {selected_config.top_p_values}")
    print(f"  Temperature values: {selected_config.temperature_values}")
    print(f"  Epsilon/Delta values: {selected_config.epsilon_delta_values}")
    print(f"  Number of executions: {selected_config.number_of_executions}")
    print(f"  Prompt: {selected_config.prompt if selected_config.prompt else 'None'}")
    print(f"  Max states: {selected_config.max_states}")
    print(f"  Check EOS: {selected_config.check_eos}")
    print(f"  Guide type: {selected_config.guide_type}")
    print()
    
    run_experiment(
        model=model, 
        tokenizer=tokenizer, 
        guide=guide, 
        top_k_values=selected_config.top_k_values, 
        top_p_values=selected_config.top_p_values,
        temperature_values=selected_config.temperature_values,
        epsilon_delta_values=selected_config.epsilon_delta_values, 
        number_of_executions=selected_config.number_of_executions, 
        experiment_name=selected_config.name,
        prompt=selected_config.prompt,
        max_states=selected_config.max_states,
        check_eos=selected_config.check_eos,
        guide_type=selected_config.guide_type
    )
    
    print("\n" + "=" * 60)
    print("Experiment completed successfully!")
    print("=" * 60)

    del model
    del tokenizer