"""Reject malformed input before allocating maps or creating output directories."""
from pathlib import Path
import numbers
import numpy as np


def _integer(value,name,minimum=1,maximum=None):
    if isinstance(value,(bool,np.bool_)) or not isinstance(value,numbers.Integral) or not np.isfinite(value) or value<minimum or (maximum is not None and value>maximum):
        raise ValueError(f'{name} must be an integer in [{minimum}, {maximum}]; got {value!r}.')


def _finite(value,name,positive=False,nonnegative=False):
    if isinstance(value,(bool,np.bool_)) or not isinstance(value,numbers.Real) or not np.isfinite(value) or (positive and value<=0) or (nonnegative and value<0):
        raise ValueError(f'{name} must be a finite valid real scalar.')


def validate_inputs(scenario,config):
    import algorithm
    _integer(scenario['uav_count'],'uav_count')
    if config.get('failure') is not None:
        from failure_replanning import validate_failure
        validate_failure(config['failure'],scenario['uav_count'])
    for name,shape in [('base_position',(3,)),('task_positions',None)]:
        value=np.asarray(scenario[name])
        if np.iscomplexobj(value) or not np.issubdtype(value.dtype,np.number) or not np.isfinite(value).all():
            raise ValueError(f'{name} must be finite real coordinates.')
        if (shape is not None and value.shape!=shape) or (shape is None and (value.ndim!=2 or value.shape[1]!=3)):
            raise ValueError(f'{name} has an invalid shape.')
    if len(scenario['task_positions']) < scenario['uav_count']:
        raise ValueError('Each UAV requires at least one task: task_count must be >= uav_count.')
    if not Path(scenario['stl_file']).is_file():
        raise FileNotFoundError(scenario['stl_file'])
    if config['algorithm']['task'] == 'PairNet_dual_value_gate_explore':
        raise ValueError(f"{config['algorithm']['task']} is a path-only algorithm")
    if config['algorithm']['path'] == 'PairNet_dual_batch_task_marginal':
        raise ValueError(f"{config['algorithm']['path']} is a task-only algorithm")
    for stage in ['task','path']:
        if config['algorithm'][stage] not in algorithm.ALGORITHM_NAMES:
            raise ValueError(f'Unsupported algorithm: {config["algorithm"][stage]}')
        options=config[stage+'_optimizer']
        _integer(options['population_size'],stage+' population_size',8)
        _integer(options['iterations'],stage+' iterations')
        budget=options['max_evaluations']
        if budget!=float('inf'):
            _integer(budget,stage+' max_evaluations')
    if config['random_seed'] is not None:
        _integer(config['random_seed'],'random_seed',0,2**32-1)
    _finite(config['terrain']['grid_resolution'],'grid_resolution',positive=True)
    _finite(config['terrain']['inflation_radius'],'inflation_radius',nonnegative=True)
    _finite(config['terrain']['ground_height'],'ground_height')
    _integer(config['matrix']['grid_stride'],'grid_stride')
    feedback=config['feedback']
    _integer(feedback['maximum_rounds'],'maximum_rounds',1)
    _integer(feedback['minimum_rounds'],'minimum_rounds',1,feedback['maximum_rounds'])
    _integer(feedback['stable_sequence_rounds'],'stable_sequence_rounds')
    for key in ['matrix_tolerance','objective_tolerance']:
        _finite(feedback[key],key,nonnegative=True)
    settings=config['objective']
    if settings.get('compute_backend','cpu') not in ('cpu','gpu'):
        raise ValueError('compute_backend must be cpu or gpu.')
    for key in ['minimum_clearance','desired_clearance','maximum_clearance','height_reference',
                'climb_reference_angle','turn_reference_angle','safe_distance','collision_sample_step',
                'interpolation_step','maximum_vertical_step']:
        _finite(settings[key],key,positive=True)
    _finite(settings['base_exemption_radius'],'base_exemption_radius',nonnegative=True)
    _integer(settings['intermediate_points'],'intermediate_points')
    if not settings['minimum_clearance']<=settings['desired_clearance']<=settings['maximum_clearance']:
        raise ValueError('Require minimum_clearance <= desired_clearance <= maximum_clearance.')
    for key in ['enabled','figures']:
        if not isinstance(config['output'][key],(bool,np.bool_)):
            raise ValueError(f'output.{key} must be boolean.')
