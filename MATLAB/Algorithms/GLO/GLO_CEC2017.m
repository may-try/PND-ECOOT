function [best_fitness, best_solution, convergence] = ...
        GLO_CEC2017(N, maxIter, lb, ub, dim, fhd, func_num)
%GLO_CEC2017 CEC2017 adapter for the original Gray Langurs Optimizer.
%   The search equations and helper functions come from Algorithms/GLO.
%   This adapter adds population initialization and omits per-iteration
%   command-window output and plotting so batch comparisons remain usable.

validateattributes(N, {'numeric'}, {'scalar','integer','>=',3});
validateattributes(maxIter, {'numeric'}, {'scalar','integer','>=',1});
validateattributes(dim, {'numeric'}, {'scalar','integer','>=',1});
if ~isa(fhd, 'function_handle')
    error('GLO_CEC2017:InvalidObjective', ...
        'fhd must be a function handle.');
end

lb = expand_bound(lb, dim, 'lb');
ub = expand_bound(ub, dim, 'ub');
if any(~isfinite(lb)) || any(~isfinite(ub)) || any(ub <= lb)
    error('GLO_CEC2017:InvalidBounds', ...
        'Bounds must be finite and every upper bound must exceed lower bound.');
end

fobj = @(x) feval(fhd, x(:), func_num);

empty_solution.X = [];
empty_solution.Cost = [];
solutions = repmat(empty_solution, N, 1);
for i = 1:N
    solutions(i).X = rand(1, dim) .* (ub - lb) + lb;
    solutions(i).Cost = fobj(solutions(i).X);
end
[~, best_index] = min([solutions.Cost]);
best = solutions(best_index);

female_fraction_one_male = 0.4;
female_fraction_multi_male = 0.3;
male_fraction_multi_male = 0.3;
migration_fraction = 0.05;
minimum_group_size = 5;

groups = Initialization(solutions, N);
convergence = zeros(1, maxIter);

for iteration = 1:maxIter
    adaptive_scale = 0.1 + (1 - iteration / maxIter)^2 * 0.9;

    % Group 1: one-male group.
    group_size = numel(groups(1).Member);
    female_count = floor(group_size * female_fraction_one_male);
    for i = 1:group_size
        if i == 1
            candidate.X = update_alpha(groups(1).Member(i).X, ...
                best.X, adaptive_scale, iteration, maxIter, lb, ub, dim);
        elseif i <= female_count
            candidate.X = update_female(groups(1).Member, ...
                1, i, dim, adaptive_scale);
        else
            candidate.X = update_child(groups(1).Member, ...
                1, female_count, dim, adaptive_scale, lb, ub);
        end
        [groups(1), best] = Elitism(groups(1), best, ...
            candidate, fobj, i, lb, ub);
    end
    [~, order] = sort([groups(1).Member.Cost]);
    groups(1).Member = groups(1).Member(order);

    % Group 2: multi-male group.
    group_size = numel(groups(2).Member);
    male_count = max(floor(group_size * male_fraction_multi_male), 1);
    female_count = max(floor(group_size * female_fraction_multi_male), 1);
    for i = 1:group_size
        if i == 1
            candidate.X = update_alpha(groups(2).Member(i).X, ...
                best.X, adaptive_scale, iteration, maxIter, lb, ub, dim);
        elseif i <= male_count
            candidate.X = update_male(groups(2).Member(i).X, ...
                best, iteration, maxIter, lb, ub);
        elseif i <= male_count + female_count
            candidate.X = update_female(groups(2).Member, ...
                male_count, i, dim, adaptive_scale);
        else
            candidate.X = update_child(groups(2).Member, ...
                male_count, female_count, dim, adaptive_scale, lb, ub);
        end
        [groups(2), best] = Elitism(groups(2), best, ...
            candidate, fobj, i, lb, ub);
    end
    [~, order] = sort([groups(2).Member.Cost]);
    groups(2).Member = groups(2).Member(order);

    % Group 3: all-male group.
    group_size = numel(groups(3).Member);
    for i = 1:group_size
        if i == 1
            candidate.X = update_alpha(groups(3).Member(i).X, ...
                best.X, adaptive_scale, iteration, maxIter, lb, ub, dim);
        else
            candidate.X = update_male(groups(3).Member(i).X, ...
                best, iteration, maxIter, lb, ub);
        end
        [groups(3), best] = Elitism(groups(3), best, ...
            candidate, fobj, i, lb, ub);
    end
    [~, order] = sort([groups(3).Member.Cost]);
    groups(3).Member = groups(3).Member(order);

    groups = Dynamism(groups, migration_fraction, minimum_group_size);
    [groups, best] = Autonomy(groups, best, iteration, maxIter, ...
        lb, ub, dim, fobj);
    convergence(iteration) = best.Cost;
end

best_fitness = best.Cost;
best_solution = best.X;
end

function values = expand_bound(values, dim, name)
values = double(values(:)');
if isscalar(values)
    values = repmat(values, 1, dim);
elseif numel(values) ~= dim
    error('GLO_CEC2017:InvalidBounds', ...
        '%s must be scalar or contain dim elements.', name);
end
end
