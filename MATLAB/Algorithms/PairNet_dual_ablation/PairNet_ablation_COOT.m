function [curve, best_position, best_fitness, diagnostics] = ...
    PairNet_ablation_COOT(N, maxIter, lb, ub, dim, fobj, func_num, observer)
% COOT: standalone entry for the agreed ablation study.
if nargin < 8, observer = []; end
[curve, best_position, best_fitness] = pairnet_ablation_coot_core( ...
    N, maxIter, lb, ub, dim, fobj, func_num, observer, false);
diagnostics = struct('mode', 'coot_source');
end
