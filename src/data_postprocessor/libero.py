import pandas as pd
import numpy as np
from scipy.spatial.transform import Rotation
from pathlib import Path
from tqdm import tqdm
import pyarrow as pa
import pyarrow.parquet as pq

def calculate_absolute_pose(
    current_states: np.ndarray, 
    delta_actions: np.ndarray
) -> np.ndarray:
    target_pos_world = current_states[:, :3] + delta_actions[:, :3]
    
    R_current = Rotation.from_rotvec(current_states[:, 3:6])
    R_delta = Rotation.from_rotvec(delta_actions[:, 3:6])
    R_next = R_delta * R_current
    
    target_rot_world_rotvec = R_next.as_rotvec()
    
    target_pose_world = np.concatenate([target_pos_world, target_rot_world_rotvec], axis=1)
    
    return target_pose_world

def add_eef_actions_to_dataset(source_data_path: str, target_data_path: str):
    source_path = Path(source_data_path)
    target_path = Path(target_data_path)

    if not source_path.is_dir():
        print(f"Error: Source path '{source_path}' is not a valid directory.")
        return

    target_path.mkdir(parents=True, exist_ok=True)
    parquet_files = sorted(list(source_path.rglob('*.parquet')))
    
    if not parquet_files:
        print(f"No .parquet files found under path '{source_path}'.")
        return

    print(f"Found a total of {len(parquet_files)} Parquet files. Starting processing...")

    for source_file in tqdm(parquet_files, desc="Processing Parquet files"):
        df = pd.read_parquet(source_file)

        states_world = np.stack(df['observation.state'].values)
        if states_world.shape[1] > 6:
            states_world = states_world[:, :6]
        
        actions_world = np.stack(df['action'].values)
        if actions_world.shape[1] > 6:
            actions_world = actions_world[:, :6]

        action_abs_pose_world = calculate_absolute_pose(states_world, actions_world)
        
        if df['action'].iloc[0].shape[0] > 6:
            gripper_action = np.stack(df['action'].values)[:, 6:]
            action_abs_world_full = np.concatenate([action_abs_pose_world, gripper_action], axis=1)
        else:
            action_abs_world_full = action_abs_pose_world

        df['world_abs_action'] = list(action_abs_world_full)

        relative_path = source_file.relative_to(source_path)
        target_file = target_path / relative_path

        target_file.parent.mkdir(parents=True, exist_ok=True)
        table = pa.Table.from_pandas(df, preserve_index=False)
        pq.write_table(
            table, 
            target_file, 
            compression='snappy', 
            use_dictionary=True
        )

    print("\nAll files processed!")
    print(f"Processed data saved to: {target_path}")


if __name__ == '__main__':
    for dataset_name in ["10", "object", "goal", "spatial"]:
        SOURCE_DATASET_ROOT_PATH = f"posttrain/libero/IPEC-COMMUNITY/libero_{dataset_name}_no_noops_1.0.0_lerobot/data"
        TARGET_DATASET_ROOT_PATH = f"posttrain/libero/IPEC-COMMUNITY/libero_{dataset_name}_no_noops_1.0.0_lerobot/data"
        
        print("="*50)
        print("Starting to add EEF frame Delta Actions (Axis-Angle Mode) to the dataset")
        print(f"Source Directory: {SOURCE_DATASET_ROOT_PATH}")
        print(f"Target Directory: {TARGET_DATASET_ROOT_PATH}")
        print("="*50)
        
        add_eef_actions_to_dataset(SOURCE_DATASET_ROOT_PATH, TARGET_DATASET_ROOT_PATH)