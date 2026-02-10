
from src.dataset.datasets.vla_dataset import LeRobotIterableDataset

DATASET_REGISTRY = {
    # pretrain
    'robot_pretrain': LeRobotIterableDataset,
    # posttrain
    'libero_posttrain': LeRobotIterableDataset,
    'robocasa_human_posttrain': LeRobotIterableDataset,
}


ROOT_DIR = "/share/dataset"

DATASET_INFO = {
    # Pretrain
    'robot_pretrain': {
        'droid': {
            'dataset_path': f"{ROOT_DIR}/pretrain/robot_control/openx_lerobot/droid",
        },
        'bridge_orig': {
            'dataset_path': f"{ROOT_DIR}/pretrain/robot_control/openx_lerobot/bridge_orig",
        },
        'bc_z': {
            'dataset_path': f"{ROOT_DIR}/pretrain/robot_control/openx_lerobot/bc_z",
        },
        'language_table': {
            'dataset_path': f"{ROOT_DIR}/pretrain/robot_control/openx_lerobot/language-table",
        },
        'fractal': {
            'dataset_path': f"{ROOT_DIR}/pretrain/robot_control/openx_lerobot/fractal20220817_data",
        },
        'kuka': {
            'dataset_path': f"{ROOT_DIR}/pretrain/robot_control/openx_lerobot/kuka",
        },
    },
    
    # Post Training Dataset Info
    'libero_posttrain': {
        'libero_spatial': {
            'dataset_path': f"{ROOT_DIR}/posttrain/libero/IPEC-COMMUNITY/libero_spatial_no_noops_1.0.0_lerobot",
        },
        'libero_object': {
            'dataset_path': f"{ROOT_DIR}/posttrain/libero/IPEC-COMMUNITY/libero_object_no_noops_1.0.0_lerobot",
        },
        'libero_goal': {
            'dataset_path': f"{ROOT_DIR}/posttrain/libero/IPEC-COMMUNITY/libero_goal_no_noops_1.0.0_lerobot",
        },
        'libero_10': {
            'dataset_path': f"{ROOT_DIR}/posttrain/libero/IPEC-COMMUNITY/libero_10_no_noops_1.0.0_lerobot",
        },
    },
    
    'robocasa_human_posttrain': {
        'single_panda_gripper.CloseDoubleDoor': {
            'dataset_path': f"{ROOT_DIR}/posttrain/robocasa_human/single_stage/CloseDoubleDoor",
        },
        'single_panda_gripper.CloseDrawer': {
            'dataset_path': f"{ROOT_DIR}/posttrain/robocasa_human/single_stage/CloseDrawer",
        },
        'single_panda_gripper.CloseSingleDoor': {
            'dataset_path': f"{ROOT_DIR}/posttrain/robocasa_human/single_stage/CloseSingleDoor",
        },

        'single_panda_gripper.CoffeePressButton': {
            'dataset_path': f"{ROOT_DIR}/posttrain/robocasa_human/single_stage/CoffeePressButton",
        },
        'single_panda_gripper.CoffeeServeMug': {
            'dataset_path': f"{ROOT_DIR}/posttrain/robocasa_human/single_stage/CoffeeServeMug",
        },
        'single_panda_gripper.CoffeeSetupMug': {
            'dataset_path': f"{ROOT_DIR}/posttrain/robocasa_human/single_stage/CoffeeSetupMug",
        },

        'single_panda_gripper.OpenDoubleDoor': {
            'dataset_path': f"{ROOT_DIR}/posttrain/robocasa_human/single_stage/OpenDoubleDoor",
        },
        'single_panda_gripper.OpenDrawer': {
            'dataset_path': f"{ROOT_DIR}/posttrain/robocasa_human/single_stage/OpenDrawer",
        },
        'single_panda_gripper.OpenSingleDoor': {
            'dataset_path': f"{ROOT_DIR}/posttrain/robocasa_human/single_stage/OpenSingleDoor",
        },

        'single_panda_gripper.PnPCabToCounter': {
            'dataset_path': f"{ROOT_DIR}/posttrain/robocasa_human/single_stage/PnPCabToCounter",
        },
        'single_panda_gripper.PnPCounterToCab': {
            'dataset_path': f"{ROOT_DIR}/posttrain/robocasa_human/single_stage/PnPCounterToCab",
        },
        'single_panda_gripper.PnPCounterToMicrowave': {
            'dataset_path': f"{ROOT_DIR}/posttrain/robocasa_human/single_stage/PnPCounterToMicrowave",
        },
        'single_panda_gripper.PnPCounterToSink': {
            'dataset_path': f"{ROOT_DIR}/posttrain/robocasa_human/single_stage/PnPCounterToSink",
        },
        'single_panda_gripper.PnPCounterToStove': {
            'dataset_path': f"{ROOT_DIR}/posttrain/robocasa_human/single_stage/PnPCounterToStove",
        },
        'single_panda_gripper.PnPMicrowaveToCounter': {
            'dataset_path': f"{ROOT_DIR}/posttrain/robocasa_human/single_stage/PnPMicrowaveToCounter",
        },
        'single_panda_gripper.PnPSinkToCounter': {
            'dataset_path': f"{ROOT_DIR}/posttrain/robocasa_human/single_stage/PnPSinkToCounter",
        },
        'single_panda_gripper.PnPStoveToCounter': {
            'dataset_path': f"{ROOT_DIR}/posttrain/robocasa_human/single_stage/PnPStoveToCounter",
        },

        'single_panda_gripper.TurnOffMicrowave': {
            'dataset_path': f"{ROOT_DIR}/posttrain/robocasa_human/single_stage/TurnOffMicrowave",
        },
        'single_panda_gripper.TurnOffSinkFaucet': {
            'dataset_path': f"{ROOT_DIR}/posttrain/robocasa_human/single_stage/TurnOffSinkFaucet",
        },
        'single_panda_gripper.TurnOffStove': {
            'dataset_path': f"{ROOT_DIR}/posttrain/robocasa_human/single_stage/TurnOffStove",
        },
        'single_panda_gripper.TurnOnMicrowave': {
            'dataset_path': f"{ROOT_DIR}/posttrain/robocasa_human/single_stage/TurnOnMicrowave",
        },
        'single_panda_gripper.TurnOnSinkFaucet': {
            'dataset_path': f"{ROOT_DIR}/posttrain/robocasa_human/single_stage/TurnOnSinkFaucet",
        },
        'single_panda_gripper.TurnOnStove': {
            'dataset_path': f"{ROOT_DIR}/posttrain/robocasa_human/single_stage/TurnOnStove",
        },
        'single_panda_gripper.TurnSinkSpout': {
            'dataset_path': f"{ROOT_DIR}/posttrain/robocasa_human/single_stage/TurnSinkSpout",
        },
    },
}