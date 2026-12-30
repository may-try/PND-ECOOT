function [curve, best_position, best_fitness, diagnostics] = ...
    PairNet_ablation_COOT_QI(N, maxIter, lb, ub, dim, fobj, func_num, observer)
% COOT_QI: standalone entry for the agreed ablation study.
if nargin < 8, observer = []; end
[curve, best_position, best_fitness] = pairnet_ablation_coot_core( ...
    N, maxIter, lb, ub, dim, fobj, func_num, observer, true);
diagnostics = struct('mode', 'coot_qi');
end
