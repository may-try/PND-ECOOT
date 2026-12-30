"""Edit scene/configuration here. All input Z values are absolute metres."""
import json
from pathlib import Path
import numpy as np


MAPS = ('Map1', 'Map2')


def scenario_config(map_name='Map1'):
    if map_name not in MAPS:
        raise ValueError(f'Unknown map: {map_name}')
    root = Path(__file__).resolve().parent
    data = root / 'data'
    scenario = json.loads((data / f'{map_name}.json').read_text(encoding='utf-8'))
    scenario['stl_file'] = str(data / f'{map_name}.stl')
    for key in ('base_position', 'task_positions'):
        scenario[key] = np.asarray(scenario[key], dtype=float)
    config=dict(algorithm=dict(task='PairNet_dual_batch_task_marginal',path='PairNet_dual_value_gate_explore'),
        task_optimizer=dict(population_size=30,iterations=500,max_evaluations=float('inf')),
        path_optimizer=dict(population_size=30,iterations=500,max_evaluations=float('inf')),
        terrain=dict(grid_resolution=2.,inflation_radius=1.,ground_height=0.),
        objective=dict(compute_backend='gpu',minimum_clearance=3.,desired_clearance=6.,maximum_clearance=45.,height_reference=10.,
            climb_reference_angle=np.deg2rad(70),turn_reference_angle=np.deg2rad(30),
            safe_distance=4.,base_exemption_radius=10.,collision_sample_step=1.,interpolation_step=.25,
            intermediate_points=10,maximum_vertical_step=5.),
        matrix=dict(grid_stride=2),
        feedback=dict(maximum_rounds=1,minimum_rounds=1,stable_sequence_rounds=1,
                      matrix_tolerance=.01,objective_tolerance=.005),
        random_seed=None,output=dict(enabled=True,figures=True,root=str(root/'results')))
    return scenario,config
