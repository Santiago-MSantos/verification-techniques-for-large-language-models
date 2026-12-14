#!/usr/bin/env bash
#
# Helper script to start the MLFlow UI
# This makes it easy to view experiment results
#

# Get the directory where this script is located
SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"

# Change to the script directory (project root)
cd "$SCRIPT_DIR"

echo "Starting MLFlow UI..."
echo "MLFlow database: $SCRIPT_DIR/mlflow_data/mlflow.db"
echo "MLFlow artifacts: $SCRIPT_DIR/mlflow_data/artifacts"
echo ""
echo "Once started, open your browser to: http://127.0.0.1:5000"
echo "Press Ctrl+C to stop the server"
echo ""

# Start MLFlow UI with the SQLite backend
mlflow ui --backend-store-uri "sqlite:///$SCRIPT_DIR/mlflow_data/mlflow.db" --default-artifact-root "$SCRIPT_DIR/mlflow_data/artifacts" --host 127.0.0.1 --port 5000
