function [best_fitness, best_solution] = pairnet_ablation_quadratic( ...
    population, best_solution, best_fitness, lb, ub, fobj, func_num)
% Exactly the current PairNet_dual QI arithmetic, including N reevaluations.
N = size(population, 1);
dim = size(population, 2);
lb = reshape(lb, 1, []); ub = reshape(ub, 1, []);
if isscalar(lb), lb = repmat(lb, 1, dim); end
if isscalar(ub), ub = repmat(ub, 1, dim); end
population_fit = zeros(N, 1);
for i = 1:N
    population_fit(i) = feval(fobj, population(i,:)', func_num);
end
population_mean = mean(population, 1);
fitness_mean = mean(population_fit);
interpolated = zeros(N, dim);
for i = 1:N
    x1 = population(i,:);
    f1 = population_fit(i);
    numerator = (x1.^2 - population_mean.^2) .* best_fitness + ...
        (population_mean.^2 - best_solution.^2) .* f1 + ...
        (best_solution.^2 - x1.^2) .* fitness_mean;
    denominator = 2.0 * ((x1 - population_mean) .* best_fitness + ...
        (population_mean - best_solution) .* f1 + ...
        (best_solution - x1) .* fitness_mean);
    small = abs(denominator) < 1.0e-12;
    denominator(small) = sign(denominator(small) + eps) * 1.0e-12;
    bounded = min(max(numerator ./ denominator, lb), ub);
    invalid = ~isfinite(bounded);
    bounded(invalid) = 0.5 * (lb(invalid) + ub(invalid));
    interpolated(i,:) = bounded;
end
interpolated_fit = zeros(N, 1);
for i = 1:N
    interpolated_fit(i) = feval(fobj, interpolated(i,:)', func_num);
end
[candidate_fit, index] = min(interpolated_fit);
if candidate_fit < best_fitness
    best_fitness = candidate_fit;
    best_solution = interpolated(index,:);
end
end
