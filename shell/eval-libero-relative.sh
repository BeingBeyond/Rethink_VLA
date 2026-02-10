#!/bin/bash

RUN_NUM=6
export CUDA_VISIBLE_DEVICES=${RUN_NUM}
export PYTHONPATH=.

# ============================================================
# Configuration
# ============================================================

# Model checkpoint directory
OUTPUT_DIR="post/relative-eef_relative-post-libero_all_2view_abs_5shot_pretrain-oxe-eef-relative"
MODEL_NAME="0060000"    # 5-shot "0030000"

EVAL_SUITES=("10" "spatial" "goal" "object")

# Server configuration
SERVER_PORT=1666${RUN_NUM}
SERVER_LOG_FILE="${OUTPUT_DIR}/server_${SERVER_PORT}.log"

# Initialize PID variables
SERVER_PID=""
EVAL_PID=""

echo "=============== Step 1: Starting Inference Server ==============="
echo "Model directory: ${OUTPUT_DIR}"

# --- Server Configuration ---
MODEL_PATH="${OUTPUT_DIR}"
DATA_CONFIG_NAME="libero_nonorm"
EMBODIMENT_TAG="libero"
DATASET_NAME="libero_posttrain"

SERVER_SEED=42
SERVER_PROMPT_TEMP=long
SERVER_MAX_VIEW_NUM=-1

# --- Evaluation Configuration ---
EVAL_SEED=41
EVAL_CHUNK_SIZE=8
EVAL_ACTION_TYPE="eef_relative"
EVAL_DATA_CONFIG_NAME="libero"
NUM_TRIALS=50
NUM_SAVE_VIDEOS=3
EVAL_LOG_INTERVAL=10

# --- Helper Functions ---
kill_tree() {
    local _pid=$1
    local _sig=${2:-9}
    if [ -z "$_pid" ]; then return; fi
    local _children=$(pgrep -P "$_pid")
    for _child in $_children; do
        kill_tree "$_child" "$_sig"
    done
    if kill -0 "$_pid" 2>/dev/null; then
        echo "    -> Cleaning up process PID: $_pid"
        kill -$_sig "$_pid" 2>/dev/null
    fi
}

cleanup() {
    echo ""
    echo "=============== Cleanup ==============="
    if [ -n "$EVAL_PID" ]; then
        echo "Cleaning up evaluation task (PID: $EVAL_PID) and all child processes..."
        kill_tree "$EVAL_PID"
    fi
    if [ -n "$SERVER_PID" ]; then
        echo "Cleaning up server process (PID: $SERVER_PID)..."
        kill -9 ${SERVER_PID} 2>/dev/null
    fi
    echo "Checking port ${SERVER_PORT} occupation..."
    PIDS_ON_PORT=$(lsof -t -i:${SERVER_PORT})
    if [ -n "$PIDS_ON_PORT" ]; then
        echo "${PIDS_ON_PORT}" | xargs kill -9 2>/dev/null
    else
        echo "Port ${SERVER_PORT} released."
    fi
}

trap cleanup EXIT INT TERM

echo ""
echo "=============== Step 2: Starting Server ==============="

echo "Starting inference server in background..."
nohup python -u -m src.inference.run_server_vla \
    --model-path "${MODEL_PATH}" \
    --port ${SERVER_PORT} \
    --data-config-name "${DATA_CONFIG_NAME}" \
    --dataset-name "${DATASET_NAME}" \
    --model-name ${MODEL_NAME} \
    --embodiment-tag "${EMBODIMENT_TAG}" \
    --seed "${SERVER_SEED}" \
    --prompt-template "${SERVER_PROMPT_TEMP}" \
    --max-view-num $SERVER_MAX_VIEW_NUM \
    --no-use-fixed-view > "${SERVER_LOG_FILE}" 2>&1 &

SERVER_PID=$!
echo "Inference server PID: ${SERVER_PID}"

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
echo "=============== Step 3: Starting Evaluation Loop ==============="

for SUITE_NAME in "${EVAL_SUITES[@]}"; do
    
    echo "-----------------------------------------------------------------------"
    echo ">>> Starting evaluation for Suite: libero_${SUITE_NAME}"
    echo "-----------------------------------------------------------------------"

    CURRENT_EVAL_LOG_FILE="${OUTPUT_DIR}/evaluation_run_${SUITE_NAME}_${SERVER_PORT}.log"
    
    rm -f "${OUTPUT_DIR}/.eval_pid_${SERVER_PORT}"

    (
        source ~/miniconda3/etc/profile.d/conda.sh
        conda activate libero
        echo "Conda environment activated: libero"

        echo "Starting evaluation script for libero_${SUITE_NAME}..."
        
        python -m src.benchmark.libero.run_libero_eval_fast \
            --task_suite_name "libero_${SUITE_NAME}" \
            --port $SERVER_PORT \
            --seed $EVAL_SEED \
            --num_open_loop_steps $EVAL_CHUNK_SIZE \
            --num_trials_per_task $NUM_TRIALS \
            --num_save_videos_per_task $NUM_SAVE_VIDEOS \
            --log_interval $EVAL_LOG_INTERVAL \
            --action_type $EVAL_ACTION_TYPE \
            --data_config_name $EVAL_DATA_CONFIG_NAME > "${CURRENT_EVAL_LOG_FILE}" 2>&1 &

        INNER_PID=$!
        echo "Evaluation process PID (Suite: ${SUITE_NAME}): $INNER_PID"

        # Write PID to temp file
        echo $INNER_PID > "${OUTPUT_DIR}/.eval_pid_${SERVER_PORT}"

        # Follow logs
        tail -f "${CURRENT_EVAL_LOG_FILE}" --pid=$INNER_PID

        wait $INNER_PID
        EXIT_CODE=$?
        
        exit $EXIT_CODE

    ) & 

    SUBSHELL_PID=$!

    # Wait for PID file update
    sleep 2
    if [ -f "${OUTPUT_DIR}/.eval_pid_${SERVER_PORT}" ]; then
        EVAL_PID=$(cat "${OUTPUT_DIR}/.eval_pid_${SERVER_PORT}")
        echo "Main script captured PID for libero_${SUITE_NAME}: $EVAL_PID"
    fi

    # Wait for current suite to finish
    wait $SUBSHELL_PID
    
    echo ">>> Completed suite: libero_${SUITE_NAME}"
    echo "    Log saved to: ${CURRENT_EVAL_LOG_FILE}"
    echo ""
    
    EVAL_PID=""

done

echo ""
echo "=============== All Evaluations Complete ==============="
echo "Results saved to: ${OUTPUT_DIR}"
# Script ends, cleanup automatically triggered (Server will be killed here)