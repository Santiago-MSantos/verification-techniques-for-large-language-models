import datetime
import os
import tempfile
import torch
import time
import mlflow
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer
from pymodelextractor.learners.observation_table_learners.translators.\
    fa_observation_table_translator import FAObservationTableTranslator

from src import (
    PDFAAcceptorWrapper,
    BatchPAC,
    CustomGuidingWDFASequenceGenerator,
    CustomDfaDotExportingStrategy,
)
from wrappers import QwenAcceptorWrapper
from learners import GeneralTeacher, GeneralLStarLearner
from mlflow_config import setup_mlflow, get_or_create_experiment

torch.manual_seed(42)

def get_torch_model(model_id="Qwen/Qwen3-4B"):
    assert torch.cuda.is_available(), "CUDA is not available."

    device = torch.device("cuda")

    # load the tokenizer and the model  
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        dtype="auto",
    ).to(device)

    # Make sure the tokenizer is set to left padding for decoder-only architectures
    tokenizer.padding_side = "left"

    return model, tokenizer

def run_experiment(
    model,
    tokenizer,
    guide,
    top_k_values,
    top_p_values,
    temperature_values,
    epsilon_delta_values,
    number_of_executions,
    experiment_name,
    prompt=None,
    max_states=11,
    check_eos=True,
    guide_type="unknown"
):
    """
    Run experiments with MLFlow tracking.
    
    Args:
        guide_type: Type of guide being used (scientific_notation, simple_notation, etc.)
                   This will be logged as a parameter in MLFlow.
    """
    # Setup MLFlow
    setup_mlflow()
    
    # Get model ID for experiment grouping
    model_id_str = model.config._name_or_path if hasattr(model.config, '_name_or_path') else "unknown"
    
    # Create or get experiment based on configured strategy
    experiment_id = get_or_create_experiment(
        experiment_name=experiment_name,
        model_id=model_id_str,
        guide_type=guide_type
    )
    
    pbar = tqdm(total=len(top_k_values) * len(top_p_values) * len(temperature_values) * len(epsilon_delta_values) * number_of_executions)
    
    batch_id = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
    
    for top_k in top_k_values:
        for top_p in top_p_values:
            for temperature in temperature_values:
                for epsilon_delta in epsilon_delta_values:
                    for i in range(number_of_executions):
                        # Create descriptive run name with key parameters
                        run_name = f"k{top_k}_p{top_p}_t{temperature}_e{epsilon_delta}_run{i}"
                        
                        # Start MLflow run for this execution
                        with mlflow.start_run(experiment_id=experiment_id, run_name=run_name):
                            # Log tags for grouping and filtering
                            mlflow.set_tag("batch_id", batch_id)
                            mlflow.set_tag("guide_type", guide_type)
                            mlflow.set_tag("experiment_config", experiment_name)
                            mlflow.set_tag("model_id", model_id_str)
                            
                            # Log parameters
                            mlflow.log_param("top_k", top_k)
                            mlflow.log_param("top_p", top_p if top_p is not None else "None")
                            mlflow.log_param("temperature", temperature)
                            mlflow.log_param("epsilon", epsilon_delta)
                            mlflow.log_param("delta", epsilon_delta)
                            mlflow.log_param("check_eos", check_eos)
                            mlflow.log_param("max_states", max_states)
                            mlflow.log_param("run_number", i)
                            mlflow.log_param("guide_type", guide_type)
                            mlflow.log_param("prompt", prompt if prompt is not None else "None")
                            mlflow.log_param("model_id", model_id_str)
                            mlflow.log_param("experiment_config", experiment_name)
                            
                            max_query_length = -1 # No bound for query length
                            max_time = 500 # seconds
                            #max_time = 5000 # seconds
                            learner = GeneralLStarLearner(FAObservationTableTranslator(), max_states, max_query_length, 
                                           max_time)

                            wrapped_guide = PDFAAcceptorWrapper(guide, guide.alphabet)  # Used in the GPT2 Wrapper
                            wrapper = QwenAcceptorWrapper(
                                wrapped_guide,
                                guide.alphabet,
                                model,
                                tokenizer,
                                topk=top_k,
                                topp=top_p,
                                temperature=temperature,
                                check_is_defined=True,
                                debug=False,
                                prompt=prompt,
                                batch_size=128,
                                check_eos=check_eos
                            )

                            # Change random seed in generator to get more robust results
                            gen = CustomGuidingWDFASequenceGenerator(
                                guide, 
                                max_seq_length=1, 
                                random_stop_proba=0.0, 
                                random_seed=i
                                )  # Max seq length is a unused parameter that should be fixed in the generator
                            
                            teacher = GeneralTeacher(
                                wrapper,
                                BatchPAC(
                                    guide.alphabet,
                                    compute_epsilon_star=False,
                                    epsilon=epsilon_delta,
                                    delta=epsilon_delta,
                                    sequence_generator=gen,
                                ),
                            )

                            start_time = time.time()
                            result = learner.learn(teacher, log_hierachy=0)
                            learning_time = time.time() - start_time

                            dfa = result.model
                            extracted_number_states = len(dfa.states)
                            equivalence_query_count = result.info["equivalence_queries_count"]
                            membership_query_count = result.info["membership_queries_count"]
                            bound = result.info['stopped_by_bound']
                            
                            # Determine which bound was hit (if any)
                            bound_type = bound if bound else "none"

                            # Export the learned DFA to a temporary directory for MLflow logging
                            with tempfile.TemporaryDirectory() as temp_dir:
                                dfa_filename = f"model_epsilondelta{epsilon_delta}_topk{top_k}_instance_{i}"
                                CustomDfaDotExportingStrategy().export(
                                    result.model,
                                    temp_dir,
                                    dfa_filename,
                                )
                                
                                # Log the DFA artifact to MLFlow
                                dfa_file_path = os.path.join(temp_dir, f"{dfa_filename}.dot")
                                if os.path.exists(dfa_file_path):
                                    mlflow.log_artifact(dfa_file_path, artifact_path="learned_dfa")
                            
                            # Log metrics to MLFlow
                            mlflow.log_metric("extracted_number_states", extracted_number_states)
                            mlflow.log_metric("equivalence_query_count", equivalence_query_count)
                            mlflow.log_metric("membership_query_count", membership_query_count)
                            mlflow.log_metric("learning_time_seconds", learning_time)
                            mlflow.log_metric("stopped_by_bound", 1 if bound else 0)
                            
                            # Log bound type as parameter for easy filtering
                            mlflow.log_param("bound_type", bound_type)

                        pbar.update()
    
    pbar.close()