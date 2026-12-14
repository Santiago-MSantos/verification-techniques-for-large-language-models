"""
MLFlow configuration module for experiments tracking.
All MLFlow data is stored locally in the repository for version control.
"""
import os
import mlflow
from pathlib import Path


# Define the MLFlow data directory inside the repository
MLFLOW_DATA_DIR = Path(__file__).parent / "mlflow_data"
MLFLOW_DB_PATH = MLFLOW_DATA_DIR / "mlflow.db"
MLFLOW_ARTIFACTS_DIR = MLFLOW_DATA_DIR / "artifacts"


def setup_mlflow():
    """
    Configure MLFlow to store all tracking data inside the repository using SQLite backend.
    This ensures all experiments, artifacts, and logs can be committed to version control.
    
    Uses SQLite database backend (recommended as of Feb 2026) instead of deprecated file-based backend.
    """
    # Create the mlflow data directory if it doesn't exist
    MLFLOW_DATA_DIR.mkdir(exist_ok=True)
    MLFLOW_ARTIFACTS_DIR.mkdir(exist_ok=True)
    
    # Set the tracking URI to use SQLite database backend
    tracking_uri = f"sqlite:///{MLFLOW_DB_PATH.absolute()}"
    mlflow.set_tracking_uri(tracking_uri)
    
    print(f"MLFlow tracking URI set to: {tracking_uri}")
    print(f"MLFlow artifacts location: {MLFLOW_ARTIFACTS_DIR.absolute()}")
    return tracking_uri


def get_or_create_experiment(experiment_name: str = None, model_id: str = None, guide_type: str = None) -> str:
    """
    Get an existing MLFlow experiment or create a new one based on organization strategy.
    
    Args:
        experiment_name: Name of the experiment configuration (used as tag)
        model_id: Model identifier
        guide_type: Type of guide
        
    Returns:
        experiment_id: ID of the experiment
    """

    # All runs in one experiment
    exp_name = "experiments_2026"
    experiment = mlflow.get_experiment_by_name(exp_name)
    
    if experiment is None:
        # Create experiment with artifacts stored in repository
        experiment_id = mlflow.create_experiment(
            exp_name,
            artifact_location=str(MLFLOW_ARTIFACTS_DIR.absolute())
        )
        print(f"Created new MLFlow experiment: {exp_name} (ID: {experiment_id})")
    else:
        experiment_id = experiment.experiment_id
        print(f"Using existing MLFlow experiment: {exp_name} (ID: {experiment_id})")
    
    return experiment_id
