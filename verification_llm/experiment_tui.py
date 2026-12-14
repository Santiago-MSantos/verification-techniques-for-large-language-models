"""
Textual TUI for managing and running experiments.
This interface allows selecting and running experiment configurations.
Generated using Claude Sonnet 4.5
"""
import yaml
from typing import Optional, Dict, Any
from textual.app import App, ComposeResult
from textual.reactive import reactive
from textual.containers import Container, Horizontal, Vertical, VerticalScroll
from textual.widgets import Header, Footer, Static, Label, Input, Select, ListItem, ListView
from textual.binding import Binding
from textual.screen import Screen


class ModelConfig:
    """Represents a model option for an experiment"""
    
    def __init__(self, model_data: Dict[str, Any], name: str = None):
        self.name = name  # Friendly key name (e.g., "qwen_4b")
        self.id = model_data.get('id', '')
        self.result_path_suffix = model_data.get('result_path_suffix', '')
        # Allow model-specific overrides
        self.top_k_values = model_data.get('top_k_values')
        self.top_p_values = model_data.get('top_p_values')
        self.temperature_values = model_data.get('temperature_values')


class ExperimentConfig:
    """Represents an experiment configuration with support for multiple models"""
    
    def __init__(self, name: str, config: Dict[str, Any], global_models: Dict[str, ModelConfig] = None):
        self.name = name  # Unique key for YAML storage
        self.display_name = config.get('display_name', name)  # Display name (can be duplicate)
        self.description = config.get('description', 'No description')
        
        self.models = list(global_models.values()) if global_models else []
        self.result_path_template = config.get('result_path_template', './experiments/results/{model}')
        self.model_id = config.get('model_id', None)
        self.result_path = config.get('result_path', None)
        
        self.guide_type = config.get('guide_type', 'scientific_notation')
        self.top_k_values = config.get('top_k_values', [10, 20])
        self.top_p_values = config.get('top_p_values', [None])
        self.temperature_values = config.get('temperature_values', [1.0])
        self.epsilon_delta_values = config.get('epsilon_delta_values', [0.001])
        self.number_of_executions = config.get('number_of_executions', 1)
        self.prompt = config.get('prompt', None)
        self.max_states = config.get('max_states', None)
        self.check_eos = config.get('check_eos', True)
    
    def create_config_for_model(self, model: ModelConfig) -> 'ExperimentConfig':
        """Create a concrete config for a specific model"""       
        # Create a new config dict with the selected model
        config_dict = {
            'display_name': self.display_name,
            'description': self.description,
            'model_id': model.id,
            'guide_type': self.guide_type,
            'top_k_values': model.top_k_values or self.top_k_values,
            'top_p_values': model.top_p_values or self.top_p_values,
            'temperature_values': model.temperature_values or self.temperature_values,
            'epsilon_delta_values': self.epsilon_delta_values,
            'number_of_executions': self.number_of_executions,
            'result_path': self.result_path_template.format(model=model.result_path_suffix),
            'prompt': self.prompt,
            'max_states': self.max_states,
            'check_eos': self.check_eos
        }
        
        return ExperimentConfig(f"{self.name}_{model.result_path_suffix}", config_dict)
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary format"""
        return {
            'display_name': self.display_name,
            'description': self.description,
            'model_id': self.model_id,
            'guide_type': self.guide_type,
            'top_k_values': self.top_k_values,
            'top_p_values': self.top_p_values,
            'temperature_values': self.temperature_values,
            'epsilon_delta_values': self.epsilon_delta_values,
            'number_of_executions': self.number_of_executions,
            'result_path': self.result_path,
            'prompt': self.prompt,
            'max_states': self.max_states,
            'check_eos': self.check_eos
        }


class InfoScreen(Screen):
    """Screen for displaying complete experiment information"""
    
    BINDINGS = [
        Binding("escape", "dismiss", "Back"),
        Binding("i", "dismiss", "Close"),
        Binding("q", "dismiss", "Close"),
    ]
    
    def __init__(self, experiment: ExperimentConfig):
        super().__init__()
        self.experiment = experiment
    
    def _format_list(self, values):
        """Format a list for display, properly showing None values"""
        if not values:
            return "\\[]"
        formatted = [str(v) if v is not None else "None" for v in values]
        return f"\\[{', '.join(formatted)}]"
    
    def compose(self) -> ComposeResult:
        with VerticalScroll(id="info-container"):
            yield Label(f"Experiment Information: {self.experiment.name}", classes="info-header")
            yield Label("")  # Blank line
            
            # Display all configuration details
            yield Label(f"Display Name: {self.experiment.display_name}", classes="info-field")
            yield Label(f"Config Key: {self.experiment.name}", classes="info-field")
            yield Label("")
            
            yield Label(f"Description:", classes="info-label")
            yield Label(f"  {self.experiment.description}", classes="info-value")
            yield Label("")
            
            # Show model information
            # if self.experiment.has_multiple_models():
            #     yield Label(f"Available Models ({len(self.experiment.models)}):", classes="info-label")
            #     for model in self.experiment.models:
            #         yield Label(f"  • {model.id}", classes="info-value")
            #     yield Label("")
            #     yield Label(f"Result Path Template: {self.experiment.result_path_template}", classes="info-field")
            # else:
            #     yield Label(f"Model ID: {self.experiment.model_id}", classes="info-field")
            #     yield Label(f"Result Path: {self.experiment.result_path}", classes="info-field")
            
            yield Label(f"Guide Type: {self.experiment.guide_type}", classes="info-field")
            yield Label("")
            
            yield Label(f"Top-K Values: {self._format_list(self.experiment.top_k_values)}", classes="info-field")
            yield Label(f"Top-P Values: {self._format_list(self.experiment.top_p_values)}", classes="info-field")
            yield Label(f"Temperature Values: {self._format_list(self.experiment.temperature_values)}", classes="info-field")
            yield Label(f"Epsilon/Delta Values: {self._format_list(self.experiment.epsilon_delta_values)}", classes="info-field")
            yield Label("")
            
            yield Label(f"Number of Executions: {self.experiment.number_of_executions}", classes="info-field")
            yield Label(f"Max States: {self.experiment.max_states}", classes="info-field")
            yield Label(f"Check EOS: {self.experiment.check_eos}", classes="info-field")
            yield Label("")
            
            yield Label(f"Prompt:", classes="info-label")
            if self.experiment.prompt:
                yield Label(f'  "{self.experiment.prompt}"', classes="info-value")
            else:
                yield Label(f"  None", classes="info-value")
        
        yield Footer()


class ModelSelectionScreen(Screen):
    """Screen for selecting a model from available options"""
    
    BINDINGS = [
        Binding("escape", "dismiss", "Back"),
        Binding("q", "dismiss", "Back"),
        Binding("up", "move_selection(-1)", "Up", show=False),
        Binding("down", "move_selection(1)", "Down", show=False),
        Binding("k", "move_selection(-1)", "Up", show=False),
        Binding("j", "move_selection(1)", "Down", show=False),
        Binding("r", "select_model", "Select & Run"),
        Binding("1", "select_by_index(0)", "Model 1", show=False),
        Binding("2", "select_by_index(1)", "Model 2", show=False),
        Binding("3", "select_by_index(2)", "Model 3", show=False),
        Binding("4", "select_by_index(3)", "Model 4", show=False),
        Binding("5", "select_by_index(4)", "Model 5", show=False),
        Binding("6", "select_by_index(5)", "Model 6", show=False),
        Binding("7", "select_by_index(6)", "Model 7", show=False),
        Binding("8", "select_by_index(7)", "Model 8", show=False),
        Binding("9", "select_by_index(8)", "Model 9", show=False),
    ]
    
    def __init__(self, experiment: ExperimentConfig):
        super().__init__()
        self.experiment = experiment
        self.selected_index = 0
        self.selected_model = None
    
    def compose(self) -> ComposeResult:
        with VerticalScroll(id="model-container"):
            yield Label(f"Select Model for: {self.experiment.display_name}", classes="info-header")
            yield Label(f"{self.experiment.description}", classes="info-value")
            yield Label("")  # Blank line
            yield Label("Available Models (↑↓/jk=move, r=select, esc=back):", classes="info-label")
            yield Label("")  # Blank line
            
            for idx, model in enumerate(self.experiment.models):
                selected_marker = "►" if idx == self.selected_index else " "
                # Show both the key name and full model ID for clarity
                display_text = f"{model.name}: {model.id}" if model.name else model.id
                yield Label(
                    f"{selected_marker}{idx+1}. {display_text}",
                    classes="model-option",
                    id=f"model-{idx}"
                )
        
        yield Footer()
    
    def _update_selection_display(self) -> None:
        """Update the visual display of selection markers"""
        for idx, model in enumerate(self.experiment.models):
            try:
                label = self.query_one(f"#model-{idx}", Label)
                selected_marker = "►" if idx == self.selected_index else " "
                # Show both the key name and full model ID for clarity
                display_text = f"{model.name}: {model.id}" if model.name else model.id
                label.update(f"{selected_marker}{idx+1}. {display_text}")
            except:
                pass
    
    def action_move_selection(self, delta: int) -> None:
        """Move selection up or down"""
        if not self.experiment.models:
            return
        self.selected_index = (self.selected_index + delta) % len(self.experiment.models)
        self._update_selection_display()
    
    def action_select_by_index(self, index: int) -> None:
        """Select a model by index (1-9)"""
        if 0 <= index < len(self.experiment.models):
            self.selected_model = self.experiment.models[index]
            self.dismiss(self.selected_model)
    
    def action_select_model(self) -> None:
        """Select the currently highlighted model"""
        if 0 <= self.selected_index < len(self.experiment.models):
            self.selected_model = self.experiment.models[self.selected_index]
            self.dismiss(self.selected_model)


class ExperimentTUI(App):
    """Main TUI application for experiment management"""
    
    CSS = """
    Screen {
        background: $surface;
    }
    
    Header {
        display: none;
    }
    
    #main-container {
        height: 100%;
        padding: 0 1;
    }
    
    #experiment-list {
        height: 1fr;
        border: none;
        margin: 0;
        padding: 0;
    }
    
    .compact-header {
        height: auto;
        text-style: bold;
        color: $accent;
        margin: 0;
        padding: 0;
    }
    
    Label {
        margin: 0;
        padding: 0;
        height: auto;
    }
    
    Input {
        margin: 0;
        height: 1;
    }
    
    #info-container {
        height: 100%;
        padding: 0 1;
    }
    
    .info-header {
        text-style: bold;
        color: $accent;
        height: auto;
    }
    
    .info-field {
        height: auto;
        color: $text;
    }
    
    .info-label {
        height: auto;
        text-style: bold;
        color: $text;
    }
    
    .info-value {
        height: auto;
        color: $text-muted;
    }
    
    .experiment-item {
        height: auto;
        padding: 0;
        margin: 0;
    }
    
    .experiment-name {
        text-style: bold;
        color: $accent;
        height: auto;
    }
    
    .experiment-desc {
        color: $text-muted;
        height: auto;
    }
    
    .experiment-info {
        height: auto;
        width: 1fr;
    }
    
    .model-header {
        text-style: bold;
        color: $success;
        height: auto;
        background: $primary-background;
        margin: 0;
        padding: 0;
    }
    
    #model-container {
        height: 100%;
        padding: 0 1;
    }
    
    .model-option {
        height: auto;
        color: $text;
    }
    """
    
    BINDINGS = [
        Binding("q", "quit", "Quit"),
        Binding("up", "move_selection(-1)", "Up", show=False),
        Binding("down", "move_selection(1)", "Down", show=False),
        Binding("k", "move_selection(-1)", "Up", show=False),
        Binding("j", "move_selection(1)", "Down", show=False),
        Binding("1", "select_experiment(0)", "Exp 1", show=False),
        Binding("2", "select_experiment(1)", "Exp 2", show=False),
        Binding("3", "select_experiment(2)", "Exp 3", show=False),
        Binding("4", "select_experiment(3)", "Exp 4", show=False),
        Binding("5", "select_experiment(4)", "Exp 5", show=False),
        Binding("6", "select_experiment(5)", "Exp 6", show=False),
        Binding("7", "select_experiment(6)", "Exp 7", show=False),
        Binding("8", "select_experiment(7)", "Exp 8", show=False),
        Binding("9", "select_experiment(8)", "Exp 9", show=False),
        Binding("r", "run_selected", "Run"),
        Binding("i", "info_selected", "Info"),
    ]
    
    def __init__(self, config_file: str = "experiment_configs.yaml"):
        super().__init__()
        self.config_file = config_file
        self.global_models: Dict[str, ModelConfig] = {}
        self.experiments: Dict[str, ExperimentConfig] = {}
        self.selected_experiment: Optional[ExperimentConfig] = None
        self.selected_model: Optional[ModelConfig] = None
        self.run_experiment_flag = False
        self.load_experiments()
        self.selected_index: int = 0
    
    def get_sorted_experiments(self):
        """Get experiments sorted by name"""
        return sorted(self.experiments.items(), key=lambda x: x[0])
    
    def load_experiments(self):
        """Load experiments and global models from config file"""
        try:
            with open(self.config_file, 'r') as f:
                data = yaml.safe_load(f)
                
                # Load global models first
                if data and 'models' in data:
                    for model_key, model_config in data['models'].items():
                        self.global_models[model_key] = ModelConfig(model_config, name=model_key)
                
                # Load experiments with reference to global models
                if data and 'experiments' in data:
                    for name, config in data['experiments'].items():
                        self.experiments[name] = ExperimentConfig(name, config, self.global_models)
        except FileNotFoundError:
            self.notify(f"Config file {self.config_file} not found. Starting with empty config.", 
                       severity="warning")
        except Exception as e:
            self.notify(f"Error loading config: {e}", severity="error")

    def _format_list(self, values):
        """Format a list for display, properly showing None values"""
        if not values:
            return "\\[]"
        formatted = [str(v) if v is not None else "None" for v in values]
        return f"\\[{', '.join(formatted)}]"
    
    def compose(self) -> ComposeResult:
        with Container(id="main-container"):
            yield Label("Experiments (↑↓/jk=move, i=info, r=run, q=quit):", classes="compact-header")
            
            # List of experiments
            with VerticalScroll(id="experiment-list"):
                idx = 0
                for name, exp in self.get_sorted_experiments():
                    topk_short = str(exp.top_k_values) if len(exp.top_k_values) <= 3 else f"[{exp.top_k_values[0]}..{exp.top_k_values[-1]}]"
                    eps_short = str(exp.epsilon_delta_values) if len(exp.epsilon_delta_values) <= 2 else f"[{exp.epsilon_delta_values[0]}..{exp.epsilon_delta_values[-1]}]"
                    selected_marker = "►" if idx == self.selected_index else " "
                    yield Label(
                        f"{selected_marker}{idx+1}. {exp.display_name} | K:{topk_short}, ε:{eps_short}, T:{exp.temperature_values}, P:{self._format_list(exp.top_p_values)}, x{exp.number_of_executions}",
                        classes="experiment-info",
                        id=f"exp-{idx}"
                    )
                    idx += 1
        
        yield Footer()
    
    def _update_selection_display(self) -> None:
        """Update the visual display of selection markers"""
        exp_list = self.get_sorted_experiments()
        for idx, (name, exp) in enumerate(exp_list):
            try:
                label = self.query_one(f"#exp-{idx}", Label)
                
                topk_short = str(exp.top_k_values) if len(exp.top_k_values) <= 3 else f"[{exp.top_k_values[0]}..{exp.top_k_values[-1]}]"
                eps_short = str(exp.epsilon_delta_values) if len(exp.epsilon_delta_values) <= 2 else f"[{exp.epsilon_delta_values[0]}..{exp.epsilon_delta_values[-1]}]"
                selected_marker = "►" if idx == self.selected_index else " "
                label.update(f"{selected_marker}{idx+1}. {exp.display_name} | K:{topk_short}, ε:{eps_short}, T:{exp.temperature_values}, P:{self._format_list(exp.top_p_values)}, x{exp.number_of_executions}")
            except:
                pass
    
    def action_move_selection(self, delta: int) -> None:
        """Move selection up or down"""
        if not self.experiments:
            return
        self.selected_index = (self.selected_index + delta) % len(self.experiments)
        self._update_selection_display()
        exp_list = [exp for _, exp in self.get_sorted_experiments()]
        self.selected_experiment = exp_list[self.selected_index]
    
    def action_select_experiment(self, index: int) -> None:
        """Select an experiment by index (1-9)"""
        if 0 <= index < len(self.experiments):
            self.selected_index = index
            self._update_selection_display()
            exp_list = [exp for _, exp in self.get_sorted_experiments()]
            self.selected_experiment = exp_list[index]
    
    def action_run_selected(self) -> None:
        """Run the currently selected experiment"""
        if self.experiments:
            exp_list = [exp for _, exp in self.get_sorted_experiments()]
            if 0 <= self.selected_index < len(exp_list):
                experiment = exp_list[self.selected_index]
                self.select_model_and_run(experiment)
    
    def select_model_and_run(self, experiment: ExperimentConfig) -> None:
        """Show model selection screen and run with selected model"""
        def handle_model_selection(model: Optional[ModelConfig]) -> None:
            if model:
                # Create concrete config for this model
                concrete_config = experiment.create_config_for_model(model)
                self.run_experiment(concrete_config)
        
        self.push_screen(ModelSelectionScreen(experiment), handle_model_selection)
    
    def action_info_selected(self) -> None:
        """Show detailed information about the currently selected experiment"""
        if self.experiments:
            exp_list = [exp for _, exp in self.get_sorted_experiments()]
            if 0 <= self.selected_index < len(exp_list):
                self.push_screen(InfoScreen(exp_list[self.selected_index]))
    
    def run_experiment(self, experiment: ExperimentConfig) -> None:
        """Run the selected experiment"""
        self.selected_experiment = experiment
        self.run_experiment_flag = True
        self.exit()


def run_tui(config_file: str = "experiment_configs.yaml") -> Optional[ExperimentConfig]:
    """
    Run the TUI and return the selected experiment configuration.
    Returns None if user quit without selecting an experiment.
    """
    app = ExperimentTUI(config_file)
    app.run()
    
    if app.run_experiment_flag and app.selected_experiment:
        return app.selected_experiment
    return None


if __name__ == "__main__":
    # Test the TUI
    selected = run_tui()
    if selected:
        print(f"\nSelected experiment: {selected.name}")
        print(f"Configuration: {selected.to_dict()}")
    else:
        print("\nNo experiment selected")
