function [curve, best_position, best_fitness, diagnostics] = ...
    PairNet_ablation_Random(N, maxIter, lb, ub, dim, fobj, func_num, observer)
% PairNet_random: standalone entry for the agreed ablation study.
if nargin < 8, observer = []; end
[curve, best_position, best_fitness, diagnostics] = PairNet_dual_ablation_core( ...
    N, maxIter, lb, ub, dim, fobj, func_num, 'random', observer);
end
