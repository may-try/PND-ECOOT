function cfg = pairnet_ablation_config(mode)
if nargin < 1, mode = 'formal'; end
cfg.SchemaVersion = 1;
cfg.Dimension = 30;
cfg.Population = 30;
cfg.MaxIterations = 500;
cfg.MaxEvaluations = 50000;
cfg.Runs = 30;
cfg.Functions = [1, 3:30];
cfg.LowerBound = -100;
cfg.UpperBound = 100;
cfg.BaseSeed = 20261030;
cfg.Workers = 12;
cfg.Mode = mode;
if strcmp(mode, 'smoke')
    cfg.MaxIterations = 30;
    cfg.Runs = 1;
    cfg.Functions = [1, 3, 5];
    cfg.Workers = 2;
elseif ~strcmp(mode, 'formal')
    error('PairNetAblation:InvalidMode', 'Mode must be formal or smoke.');
end
end
