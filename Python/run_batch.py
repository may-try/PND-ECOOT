"""连续运行当前场景，并将逐次结果和总体均值写入同一个 CSV。"""
import argparse
import copy
import csv
from datetime import datetime, timedelta, timezone
import math
import numbers
from pathlib import Path
import secrets
import tempfile
import time

from scenario_config import MAPS, scenario_config


FIELDS = (
    '记录类型', '运行序号', '任务分配算法', '航段规划算法', '随机种子',
    '总路径长度_m', '平均单机路径长度_m', '最终目标函数分数', '任务分配目标函数分数',
    '任务分配评价次数', '航段规划评价次数', '总评价次数',
    '耗时_s', '地形可行', '机间距离满足', '状态', '结果目录', '错误',
    '计划次数', '已记录次数', '成功次数', '失败次数', '中断次数',
)
AVERAGE_FIELDS = ('总路径长度_m', '平均单机路径长度_m', '最终目标函数分数',
                  '任务分配目标函数分数', '耗时_s',
                  '任务分配评价次数', '航段规划评价次数', '总评价次数')


def _write_summary(path, rows, runs, algorithms, state):
    """Atomic replacement keeps the last complete summary if writing fails."""
    successful = [row for row in rows if row['状态'] == '成功']
    summary = dict.fromkeys(FIELDS, '')
    summary.update(记录类型='总体均值', 任务分配算法=algorithms['task'],
                   航段规划算法=algorithms['path'], 状态=state,
                   计划次数=runs, 已记录次数=len(rows), 成功次数=len(successful),
                   失败次数=sum(row['状态'] == '失败' for row in rows),
                   中断次数=sum(row['状态'] == '中断' for row in rows))
    if successful:
        for field in AVERAGE_FIELDS:
            values = [row.get(field) for row in successful]
            # Old/custom result producers may not report FE; unknown stays blank.
            if all(value not in ('', None) for value in values):
                summary[field] = math.fsum(values) / len(successful)
    temporary = path.with_suffix('.csv.tmp')
    with temporary.open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
        writer.writerow(summary)
    temporary.replace(path)
    return summary


def run_batch(runs=30, scenario=None, config=None):
    """Run sequentially; failed attempts count toward runs, with no retries.

    Means include completed runs even when their paths are infeasible; failed
    and interrupted attempts are excluded. A fixed configured seed is respected.
    """
    if isinstance(runs, bool) or not isinstance(runs, numbers.Integral) or runs < 1:
        raise ValueError('runs 必须是正整数。')
    if scenario is None and config is None:
        scenario, config = scenario_config()
    elif scenario is None or config is None:
        raise ValueError('scenario 和 config 必须同时提供。')
    scenario, config = copy.deepcopy(scenario), copy.deepcopy(config)
    from validate_inputs import validate_inputs
    validate_inputs(scenario, config)
    # Batch runs save PNGs without creating interactive GUI windows.
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from main import main

    root = Path(config['output']['root'])
    root.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone(timedelta(hours=8))).strftime('%Y%m%d_%H%M%S_%f')
    directory = Path(tempfile.mkdtemp(prefix=f'batch_{stamp}_', dir=root))
    path = directory / 'batch_summary.csv'
    config['output']['root'] = str(directory)
    rows = []
    _write_summary(path, rows, runs, config['algorithm'], '运行中')
    print(f'批次汇总：{path}', flush=True)
    try:
        for index in range(1, runs + 1):
            run_config = copy.deepcopy(config)
            if run_config['random_seed'] is None:
                run_config['random_seed'] = secrets.randbits(32)
            row = dict.fromkeys(FIELDS, '')
            row.update(记录类型='单次运行', 运行序号=index,
                       任务分配算法=run_config['algorithm']['task'],
                       航段规划算法=run_config['algorithm']['path'],
                       随机种子=run_config['random_seed'])
            print(f'连续运行 {index}/{runs}；随机种子={run_config["random_seed"]}', flush=True)
            started = time.perf_counter()
            try:
                result = main(copy.deepcopy(scenario), run_config)
                metrics = result['final_metrics']
                values = {
                    '总路径长度_m': float(metrics['total_length']),
                    '平均单机路径长度_m': float(metrics['total_length']) / scenario['uav_count'],
                    '最终目标函数分数': float(result['final_fitness']),
                    '任务分配目标函数分数': float(result['task_fitness']),
                }
                if not all(math.isfinite(value) for value in values.values()):
                    raise ValueError('运行结果包含非有限长度或目标函数分数。')
                if values['总路径长度_m'] < 0:
                    raise ValueError('运行结果的路径长度不能为负。')
                row.update(values)
                counts = result.get('evaluation_counts')
                if counts is not None:
                    row.update(任务分配评价次数=counts['task'],
                               航段规划评价次数=counts['path'],总评价次数=counts['total'])
                row.update(地形可行=int(metrics['feasible']),
                           机间距离满足=int(metrics['spatial_separation_satisfied']),
                           状态='成功', 结果目录=result['output_directory'])
            except KeyboardInterrupt:
                row.update(状态='中断', 错误='KeyboardInterrupt: 用户中断')
                raise
            except Exception as error:
                row.update(状态='失败', 错误=f'{type(error).__name__}: {error}')
                print(f'第 {index} 次失败：{row["错误"]}', flush=True)
            finally:
                row['耗时_s'] = time.perf_counter() - started
                rows.append(row)
                plt.close('all')
            _write_summary(path, rows, runs, config['algorithm'], '运行中')
    except KeyboardInterrupt:
        _write_summary(path, rows, runs, config['algorithm'], '已中断')
        print(f'已中断，已有统计保存在：{path}', flush=True)
        raise
    state = '已完成' if all(row['状态'] == '成功' for row in rows) else '完成但有失败'
    summary = _write_summary(path, rows, runs, config['algorithm'], state)
    print(f'批次结束：成功 {summary["成功次数"]} 次，失败 {summary["失败次数"]} 次。', flush=True)
    print(f'汇总文件：{path}', flush=True)
    return dict(summary_file=path, successful_runs=summary['成功次数'], failed_runs=summary['失败次数'])


def _positive_integer(value):
    try:
        count = int(value)
    except ValueError:
        raise argparse.ArgumentTypeError('运行次数必须是正整数。') from None
    if count < 1:
        raise argparse.ArgumentTypeError('运行次数必须是正整数。')
    return count


def cli(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runs', type=_positive_integer, default=30, help='连续运行次数，默认30。')
    parser.add_argument('--map', choices=MAPS, default='Map1')
    parser.add_argument('--algorithm', choices=('COOT', 'ECOOT', 'GLO', 'ESC', 'PND-ECOOT'), default='PND-ECOOT')
    parser.add_argument('--compute-backend', choices=('cpu', 'gpu'))
    args = parser.parse_args(argv)
    scenario, config = scenario_config(args.map)
    if args.algorithm != 'PND-ECOOT':
        config['algorithm'] = dict(task=args.algorithm, path=args.algorithm)
    if args.compute_backend:
        config['objective']['compute_backend'] = args.compute_backend
    try:
        report = run_batch(args.runs, scenario, config)
    except KeyboardInterrupt:
        return 130
    return 1 if report['failed_runs'] else 0


if __name__ == '__main__':
    raise SystemExit(cli())
