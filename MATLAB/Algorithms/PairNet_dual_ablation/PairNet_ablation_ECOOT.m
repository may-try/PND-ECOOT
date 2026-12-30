function [curve, best_position, best_fitness, diagnostics] = ...
    PairNet_ablation_ECOOT(N, maxIter, lb, ub, dim, fobj, func_num, observer)
% ECOOT: standalone entry for the agreed ablation study.
if nargin < 8, observer = []; end
[curve, best_position, best_fitness] = pairnet_ablation_ecoot_core( ...
    N, maxIter, lb, ub, dim, fobj, func_num, observer);
diagnostics = struct('mode', 'ecoot_source');
end
