import pandas as pd
import numpy as np
from scipy.spatial.transform import Rotation
from pathlib import Path
from tqdm import tqdm
import pyarrow as pa
import pyarrow.parquet as pq

class RoboCasaTransformer:
    def __init__(self):
        pass

    def process_batch(self, df: pd.DataFrame) -> dict:
        # --- Observation State ---
        # base_pos: 0:3, base_rot: 3:7
        # eef_pos_world: 7:10 (xyz)
        # eef_pos_base: 10:13
        # eef_rot_world: 13:17 (quat)
        # gripper_qpos: 21:23
        obs_state = np.stack(df['observation.state'].values)
        
        curr_eef_pos_world = obs_state[:, 10:13]    # (N, 3)
        curr_eef_rot_quat = obs_state[:, 17:21]    # (N, 4) [x, y, z, w] assumption
        curr_gripper_qpos = obs_state[:, 21:23]    # (N, 2)

        # --- Action ---
        # base_motion: 0:4
        # control_mode: 4:5
        # eef_pos: 5:8 (xyz world delta)
        # eef_rot: 8:11 (axis_angle world delta)
        # gripper_open: 11:12 (0 open 1 close)
        actions = np.stack(df['action'].values)
        
        delta_pos_world = actions[:, 0:3]          # (N, 3)
        delta_rot_world_vec = actions[:, 3:6]     # (N, 3)
        gripper_action_raw = actions[:, 6:7]     # (N, 1)

        R_curr = Rotation.from_quat(curr_eef_rot_quat)
        curr_eef_rot_vec = R_curr.as_rotvec()
        R_delta = Rotation.from_rotvec(delta_rot_world_vec)

        gripper_action_new = 1.0 - gripper_action_raw

        # === 1. world_abs_state ===
        # eef_pos (3) + eef_rot (3, axis_angle) + gripper_qpos (2)
        world_abs_state = np.concatenate([
            curr_eef_pos_world,
            curr_eef_rot_vec,
            curr_gripper_qpos
        ], axis=1)

        # === 2. world_abs_action ===
        target_pos = curr_eef_pos_world + delta_pos_world
        
        R_next = R_delta * R_curr
        target_rot_vec = R_next.as_rotvec()

        world_abs_action = np.concatenate([
            target_pos,
            target_rot_vec,
            gripper_action_new
        ], axis=1)

        # === 3. world_delta_action ===
        # eef_pos (3, world_delta) + eef_rot (3, world_delta) + gripper_open (1, inverted)
        world_delta_action = np.concatenate([
            delta_pos_world,
            delta_rot_world_vec,
            gripper_action_new
        ], axis=1)

        return {
            "world_abs_state": world_abs_state,
            "world_abs_action": world_abs_action,
            "world_delta_action": world_delta_action,
        }

def process_dataset_recursive(source_root: str, target_root: str):
    source_path = Path(source_root)
    target_path = Path(target_root)
    transformer = RoboCasaTransformer()

    if not source_path.exists():
        print(f"Error: Source path {source_path} does not exist.")
        return

    parquet_files = sorted(list(source_path.rglob('*.parquet')))
    print(f"Found {len(parquet_files)} parquet files. Starting processing...")

    for file_path in tqdm(parquet_files, desc="Processing Files"):
        try:
            df = pd.read_parquet(file_path)

            new_features = transformer.process_batch(df)

            df['world_abs_state'] = list(new_features['world_abs_state'])
            df['world_abs_action'] = list(new_features['world_abs_action'])
            df['world_delta_action'] = list(new_features['world_delta_action'])

            relative_path = file_path.relative_to(source_path)
            save_path = target_path / relative_path
            
            save_path.parent.mkdir(parents=True, exist_ok=True)

            table = pa.Table.from_pandas(df, preserve_index=False)
            pq.write_table(table, save_path)
            
        except Exception as e:
            print(f"\nFailed to process {file_path}: {e}")

    print(f"\nProcessing complete. Data saved to {target_path}")

if __name__ == '__main__':
    SOURCE_DIR = "posttrain/robocasa_human/single_stage"
    TARGET_DIR = "posttrain/robocasa_human/single_stage"

    print(f"Source: {SOURCE_DIR}")
    print(f"Target: {TARGET_DIR}")
    
    process_dataset_recursive(SOURCE_DIR, TARGET_DIR)