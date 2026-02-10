#!/bin/bash

RUN_NUM=1
export CUDA_VISIBLE_DEVICES=${RUN_NUM}
export PYTHONPATH=.

# ============================================================
# Configuration
# ============================================================

# Model checkpoint directory
OUTPUT_DIR="post/relative-world_relative-post-robocasa_human_abs_pretrain-oxe-eef-relative"
MODEL_NAME="0060000"  # Checkpoint iteration number

# Server configuration
NUM_TRIALS=50
SERVER_PORT=2333${RUN_NUM}
SERVER_LOG_FILE="${OUTPUT_DIR}/server_${SERVER_PORT}.log"
EVAL_LOG_FILE="${OUTPUT_DIR}/evaluation_run_${NUM_TRIALS}_${SERVER_PORT}.log"

# Initialize PID variables
SERVER_PID=""
EVAL_PID=""

echo "============================================================"
echo "=============== Step 1: Starting Inference Server ==============="
echo "============================================================"
echo "Model directory: ${OUTPUT_DIR}"

# --- Server Configuration ---
MODEL_PATH="${OUTPUT_DIR}"
DATA_CONFIG_NAME="robocasa_human_abs"
EMBODIMENT_TAG="new_embodiment"
SERVER_SEED=42
SERVER_PROMPT_TEMP=long
SERVER_MAX_VIEW_NUM=-1

# --- Helper Functions ---
# Recursively kill a PID and all its child/grandchild processes
kill_tree() {
    local _pid=$1
    local _sig=${2:-9}

    if [ -z "$_pid" ]; then return; fi

    # Find direct children (PPID = Parent PID)
    local _children=$(pgrep -P "$_pid")

    # Recursively kill children first
    for _child in $_children; do
        kill_tree "$_child" "$_sig"
    done

    # Kill the process itself
    if kill -0 "$_pid" 2>/dev/null; then
        echo "    -> Cleaning up process PID: $_pid"
        kill -$_sig "$_pid" 2>/dev/null
    fi
}

# Cleanup function
cleanup() {
    echo ""
    echo "============================================================"
    echo "=============== Cleanup ==============="
    echo "============================================================"

    # 1. Clean up evaluation process and its children
    if [ -n "$EVAL_PID" ]; then
        echo "Cleaning up evaluation task (PID: $EVAL_PID) and all child processes..."
        kill_tree "$EVAL_PID"
    fi

    # 2. Clean up server process
    if [ -n "$SERVER_PID" ]; then
        echo "Cleaning up server process (PID: $SERVER_PID)..."
        kill -9 ${SERVER_PID} 2>/dev/null
    fi

    # 3. Fallback port cleanup (prevent server residue)
    echo "Checking port ${SERVER_PORT} occupation..."
    PIDS_ON_PORT=$(lsof -t -i:${SERVER_PORT})
    if [ -n "$PIDS_ON_PORT" ]; then
        echo "Port ${SERVER_PORT} still occupied (PID: ${PIDS_ON_PORT}), force cleaning..."
        echo "${PIDS_ON_PORT}" | xargs kill -9 2>/dev/null
    else
        echo "Port ${SERVER_PORT} released."
    fi
}

# Register trap for automatic cleanup on exit/interrupt
trap cleanup EXIT INT TERM

echo ""
echo "============================================================"
echo "=============== Step 2: Starting Server ==============="
echo "============================================================"

echo "Starting inference server in background..."
nohup python -u -m src.inference.run_server_vla \
    --model-path "${MODEL_PATH}" \
    --port ${SERVER_PORT} \
    --data-config-name "${DATA_CONFIG_NAME}" \
    --dataset-name "robocasa_human_posttrain" \
    --model-name ${MODEL_NAME} \
    --embodiment-tag "${EMBODIMENT_TAG}" \
    --seed "${SERVER_SEED}" \
    --prompt-template "${SERVER_PROMPT_TEMP}" \
    --max-view-num $SERVER_MAX_VIEW_NUM \
    --no-use-fixed-view > "${SERVER_LOG_FILE}" 2>&1 &

SERVER_PID=$!
echo "Inference server PID: ${SERVER_PID}"

# --- Wait for Server to be Ready ---
echo "Waiting for server to be ready..."
MAX_RETRIES=300
COUNTER=0
SERVER_READY=false

while [ $COUNTER -lt $MAX_RETRIES ]; do
    if ! kill -0 $SERVER_PID 2>/dev/null; then
        echo "Error: Server process exited unexpectedly!"
        tail -n 10 "${SERVER_LOG_FILE}"
        exit 1
    fi
    if grep -q "Server is ready" "${SERVER_LOG_FILE}"; then
        echo "Server started successfully!"
        SERVER_READY=true
        break
    fi
    sleep 3
    ((COUNTER++))
done

if [ "$SERVER_READY" = false ]; then
    echo "Error: Server startup timeout."
    exit 1
fi

echo ""
echo "============================================================"
echo "=============== Step 3: Starting Evaluation ==============="
echo "============================================================"

# --- Evaluation Configuration ---
EVAL_SEED=41
EVAL_CHUNK_SIZE=8
EVAL_ACTION_TYPE="eef_relative"
EVAL_DATA_CONFIG_NAME="libero"  # Note: This might need to be "robocasa" depending on your eval script

# --- Run Evaluation ---
# Use subshell to isolate Conda environment, but avoid pipes to capture PID
(
    source ~/miniconda3/etc/profile.d/conda.sh
    conda activate robocasa
    echo "Conda environment activated: robocasa"

    echo "Starting evaluation script..."
    # Redirect to file instead of using pipe (tee)
    # Run in background to capture Python PID
    python -m src.benchmark.robocasa.run_robocasa_eval_fast \
        --port $SERVER_PORT \
        --seed $EVAL_SEED \
        --num_open_loop_steps $EVAL_CHUNK_SIZE \
        --action_type $EVAL_ACTION_TYPE \
        --num_trials_per_task $NUM_TRIALS \
        --local_log_dir "./experiments/robocasa_test_savevideos_logs" \
        --data_config_name $EVAL_DATA_CONFIG_NAME > "${EVAL_LOG_FILE}" 2>&1 &

    # Capture Python process PID (this is subshell internal variable, needs to pass out)
    INNER_PID=$!
    echo "Evaluation process PID: $INNER_PID"

    # Write PID to temp file for parent shell to read (subshell vars can't directly pass to parent)
    echo $INNER_PID > "${OUTPUT_DIR}/.eval_pid_${SERVER_PORT}"

    # Simulate tee: display logs in terminal and follow PID
    # When INNER_PID exits, tail will also exit automatically
    tail -f "${EVAL_LOG_FILE}" --pid=$INNER_PID

    # Wait for Python process to finish, get exit code
    wait $INNER_PID
    EXIT_CODE=$?

    # Exit subshell
    exit $EXIT_CODE

) & # Entire subshell runs in background, but the key is the logic inside

# Get subshell PID (for waiting entire block to finish)
SUBSHELL_PID=$!

# Wait a moment for subshell to generate PID file
sleep 2
if [ -f "${OUTPUT_DIR}/.eval_pid_${SERVER_PORT}" ]; then
    EVAL_PID=$(cat "${OUTPUT_DIR}/.eval_pid_${SERVER_PORT}")
    echo "Main script captured evaluation process PID: $EVAL_PID"
fi

# Wait for entire evaluation process to complete
wait $SUBSHELL_PID

echo ""
echo "============================================================"
echo "=============== Evaluation Complete ==============="
echo "============================================================"
echo "Results saved to: ${OUTPUT_DIR}"
echo "Server log: ${SERVER_LOG_FILE}"
echo "Evaluation log: ${EVAL_LOG_FILE}"

