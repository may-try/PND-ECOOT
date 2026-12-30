function [convergence, best_solution, best_fitness, diagnostics] = ...
        PairNet_dual(N, maxIter, lb, ub, dim, fobj, func_num)
%PAIRNET_DUAL ECOOT with gated PairNets for followers and leaders.
%   Each follower creates three native-style proposals: follow, chain, and
%   explore. PairNet selects one proposal for a real objective evaluation.
%   Each leader creates five native ECOOT proposals and a second PairNet
%   selects one for evaluation. Candidate generation does not call the
%   objective function, so every follower and leader still receives exactly
%   one real evaluation per iteration.
%
%   The follower label is 1 when the selected proposal improves that
%   follower's previous fitness. The leader label is 1 when the selected
%   proposal improves the current global best. Accuracy gating preserves
%   random selection while either network is unreliable.
%
%   本文件的辅助函数均定义在主函数后，可搜索 "function 函数名" 定位。
%   候选选择：select_candidate -> gated_probability；使用网络时再调用
%   pairnet_forward -> stable_sigmoid。
%   在线训练：update_pairnet -> train_pairnet -> pairnet_accuracy；
%   非训练轮由 update_pairnet 直接调用 pairnet_accuracy。
%   训练与准确率计算调用 archive_values、balanced_indices；训练还调用
%   clip_gradients。档案由 initialize_archive 创建、archive_add 写入。
%   clone_network_stream 创建角色专用 RandStream，沿调用链传入随机函数；
%   fobj 是调用方传入的目标函数句柄。

mode = 'pairnet_dual';
validateattributes(N, {'numeric'}, {'scalar','integer','>=',2});
validateattributes(maxIter, {'numeric'}, {'scalar','integer','>=',1});
validateattributes(dim, {'numeric'}, {'scalar','integer','>=',1});
if ~isa(fobj, 'function_handle')
    error('PairNet_dual:InvalidObjective', ...
        'fobj must be a function handle.');
end
lb = expand_bound(lb, dim, 'lb');
ub = expand_bound(ub, dim, 'ub');
if any(~isfinite(lb)) || any(~isfinite(ub)) || any(ub <= lb)
    error('PairNet_dual:InvalidBounds', ...
        'Bounds must be finite and every upper bound must exceed lower bound.');
end

follower_candidate_count = 3;
leader_candidate_count = 5;

requested_leader_count = ceil(0.10 * N);
leader_count = max(1, requested_leader_count);
leader_count = min(N - 1, leader_count);
follower_count = N - leader_count;
span = ub - lb;
q = 0.30;
d = 0.10;

hidden_size = max(12, dim);
net_cfg.hidden_size = min(32, hidden_size);
net_cfg.archive_capacity = 2400;
net_cfg.minimum_samples = 60;
net_cfg.train_interval = 5;
net_cfg.epochs = 10;
net_cfg.pairs_per_epoch = 128;
net_cfg.learning_rate = 0.02;
net_cfg.l2 = 1.0e-4;
net_cfg.gradient_clip = 5.0;
net_cfg.minimum_accuracy = 0.55;
net_cfg.maximum_network_probability = 0.90;

% Network randomness is isolated from the search RNG stream.
search_state = rng;
feature_count = 2 * dim + 4;
archive_capacity = net_cfg.archive_capacity;
follower_network = initialize_pairnet(feature_count, net_cfg);
% 本文件末尾的 clone_network_stream 创建 RandStream；两个角色各保存一条流。
follower_network_state = clone_network_stream();
leader_network = initialize_pairnet(feature_count, net_cfg);
leader_network_state = clone_network_stream();
rng(search_state);

follower_pos = lhsdesign(follower_count, dim) .* span + lb;
leader_pos = rand(leader_count, dim) .* span + lb;
follower_fit = evaluate_rows(follower_pos, fobj, func_num);
leader_fit = evaluate_rows(leader_pos, fobj, func_num);
[best_fitness, best_solution] = population_best( ...
    follower_pos, follower_fit, leader_pos, leader_fit);

follower_archive = initialize_archive( ...
    archive_capacity, feature_count);
leader_archive = initialize_archive( ...
    archive_capacity, feature_count);

convergence = repmat(best_fitness, 1, maxIter);
follower_stats = initialize_stats(maxIter);
leader_stats = initialize_stats(maxIter);

for iteration = 2:maxIter
    B = 2.0 - iteration / maxIter;
    A = 1.0 - iteration / maxIter;
    progress = iteration / maxIter;

    % 第 3 个实参 follower_network_state 在 update_pairnet 内接收为 network_state。
    [follower_network, follower_accuracy, trained] = ...
        update_pairnet(follower_network, follower_archive, ...
        follower_network_state, iteration, net_cfg);
    follower_stats.accuracy(iteration) = follower_accuracy;
    follower_stats.training_events = follower_stats.training_events + trained;

    % Each follower produces three proposals but evaluates only one.
    for i = 1:follower_count
        leader_index = 1 + mod(i, leader_count);
        old_position = follower_pos(i,:);
        old_fitness = follower_fit(i);
        if i > 1
            previous_position = follower_pos(i-1,:);
        else
            previous_position = leader_pos(leader_index,:);
        end
        candidates = make_follower_candidates(old_position, ...
            previous_position, leader_pos(leader_index,:), leader_pos, ...
            A, q, d, lb, ub, dim);
        features = build_pair_features(candidates, old_position, ...
            best_solution, lb, span, progress);

        [selected, selected_by_network] = ...
            select_candidate(follower_network, features, follower_archive, ...
            follower_accuracy, follower_network_state, net_cfg);
        follower_stats = count_selection( ...
            follower_stats, selected_by_network);

        selected_position = candidates(selected,:);
        selected_fitness = feval(fobj, selected_position', func_num);
        improved_follower = selected_fitness < old_fitness;
        follower_stats.selected_candidates = ...
            follower_stats.selected_candidates + 1;
        follower_stats.selected_improvements = ...
            follower_stats.selected_improvements + double(improved_follower);
        selected_features = features(selected,:);
        follower_archive = archive_add(follower_archive, ...
            selected_features, improved_follower);

        % ECOOT moves the follower even when the move is not an improvement.
        follower_pos(i,:) = selected_position;
        follower_fit(i) = selected_fitness;
    end

    for i = 1:follower_count
        leader_index = 1 + mod(i, leader_count);
        if follower_fit(i) < leader_fit(leader_index)
            [leader_pos(leader_index,:), follower_pos(i,:)] = ...
                swap_rows(leader_pos(leader_index,:), follower_pos(i,:));
            [leader_fit(leader_index), follower_fit(i)] = ...
                swap_scalars(leader_fit(leader_index), follower_fit(i));
        end
    end
    [best_fitness, best_solution] = update_best( ...
        best_fitness, best_solution, follower_pos, follower_fit);
    [best_fitness, best_solution] = update_best( ...
        best_fitness, best_solution, leader_pos, leader_fit);

    % 领导者同理，传入自己的 leader_network_state。
    [leader_network, leader_accuracy, trained] = ...
        update_pairnet(leader_network, leader_archive, ...
        leader_network_state, iteration, net_cfg);
    leader_stats.accuracy(iteration) = leader_accuracy;
    leader_stats.training_events = leader_stats.training_events + trained;

    for i = 1:leader_count
        candidates = zeros(leader_candidate_count, dim);
        for c = 1:leader_candidate_count
            candidates(c,:) = make_leader_candidate( ...
                leader_pos(i,:), best_solution, B, lb, ub, dim);
        end
        features = build_pair_features(candidates, leader_pos(i,:), ...
            best_solution, lb, span, progress);
        [selected, selected_by_network] = ...
            select_candidate(leader_network, features, leader_archive, ...
            leader_accuracy, leader_network_state, net_cfg);
        leader_stats = count_selection(leader_stats, selected_by_network);
        candidate = candidates(selected,:);
        candidate_fit = feval(fobj, candidate', func_num);
        improved_global = candidate_fit < best_fitness;
        leader_stats.selected_candidates = ...
            leader_stats.selected_candidates + 1;
        leader_stats.selected_improvements = ...
            leader_stats.selected_improvements + double(improved_global);
        selected_features = features(selected,:);
        leader_archive = archive_add(leader_archive, ...
            selected_features, improved_global);
        if improved_global
            leader_fit(i) = best_fitness;
            leader_pos(i,:) = best_solution;
            best_fitness = candidate_fit;
            best_solution = candidate;
        end
    end

    % Keep the corrected interpolation used by the saved PairNet-ECOOT.
    population = [follower_pos; leader_pos];
    population_fit = evaluate_rows(population, fobj, func_num);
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
        interpolated(i,:) = bound_position(numerator ./ denominator, lb, ub);
    end
    interpolated_fit = evaluate_rows(interpolated, fobj, func_num);
    [best_fitness, best_solution] = update_best( ...
        best_fitness, best_solution, interpolated, interpolated_fit);
    convergence(iteration) = best_fitness;
end

diagnostics.mode = mode;
diagnostics.follower_candidate_count = follower_candidate_count;
diagnostics.leader_candidate_count = leader_candidate_count;
diagnostics.follower = finalize_stats(follower_stats, follower_archive);
diagnostics.leader = finalize_stats(leader_stats, leader_archive);
diagnostics.network_selection_count = ...
    diagnostics.follower.network_selection_count + ...
    diagnostics.leader.network_selection_count;
diagnostics.random_selection_count = ...
    diagnostics.follower.random_selection_count + ...
    diagnostics.leader.random_selection_count;
diagnostics.training_events = diagnostics.follower.training_events + ...
    diagnostics.leader.training_events;
accuracies = [diagnostics.follower.mean_validation_accuracy, ...
    diagnostics.leader.mean_validation_accuracy];
accuracies = accuracies(isfinite(accuracies));
if isempty(accuracies)
    diagnostics.mean_validation_accuracy = NaN;
else
    diagnostics.mean_validation_accuracy = mean(accuracies);
end
diagnostics.selected_improvement_rate = ...
    (diagnostics.follower.selected_improvements + ...
    diagnostics.leader.selected_improvements) / max(1, ...
    diagnostics.follower.selected_candidates + ...
    diagnostics.leader.selected_candidates);
diagnostics.archive_count = follower_archive.count + leader_archive.count;
end

function expanded_bound = expand_bound(bound_values, dim, name)
expanded_bound = double(bound_values(:)');
if isscalar(expanded_bound)
    expanded_bound = repmat(expanded_bound, 1, dim);
elseif numel(expanded_bound) ~= dim
    error('PairNet_dual:InvalidBounds', ...
        '%s must be scalar or contain dim elements.', name);
end
end

function fitness_values = evaluate_rows(positions, fobj, func_num)
fitness_values = zeros(size(positions,1), 1);
for row = 1:size(positions,1)
    fitness_values(row) = feval(fobj, positions(row,:)', func_num);
end
end

function [best_fitness, best_solution] = population_best( ...
        follower_pos, follower_fit, leader_pos, leader_fit)
[best_fitness, index] = min([follower_fit; leader_fit]);
all_positions = [follower_pos; leader_pos];
best_solution = all_positions(index,:);
end

function [best_fitness, best_solution] = update_best( ...
        previous_best_fitness, previous_best_solution, ...
        candidate_positions, candidate_fitness_values)
best_fitness = previous_best_fitness;
best_solution = previous_best_solution;
[candidate_fitness, index] = min(candidate_fitness_values);
if candidate_fitness < best_fitness
    best_fitness = candidate_fitness;
    best_solution = candidate_positions(index,:);
end
end

function candidates = make_follower_candidates(current, previous, leader, ...
        leaders, A, q, d, lb, ub, dim)
if rand < 0.5
    R = -1.0 + 2.0 * rand;
    R1 = rand;
else
    R = -1.0 + 2.0 * rand(1, dim);
    R1 = rand(1, dim);
end

candidates = zeros(3, dim);
candidates(1,:) = 2.0 * R1 .* cos(2.0*pi*R) .* ...
    (leader - current) + leader;
candidates(2,:) = 0.5 * (current + previous);

distance = norm(current - leader);
if distance > d * mean_distance_to_leaders(current, leaders) && rand < q
    candidates(3,:) = current + (rand(1, dim) - 0.5) * d * distance;
else
    target = rand(1, dim) .* (ub - lb) + lb;
    candidates(3,:) = current + A * R1 .* (target - current);
end
for row = 1:size(candidates,1)
    candidates(row,:) = bound_position(candidates(row,:), lb, ub);
end
end

function candidate = make_leader_candidate(leader, best, B, lb, ub, dim)
if rand < 0.5
    R = -1.0 + 2.0 * rand;
    R3 = rand;
else
    R = -1.0 + 2.0 * rand(1, dim);
    R3 = rand(1, dim);
end
if rand < 0.5
    candidate = B * R3 .* cos(2.0*pi*R) .* (best - leader) + best;
else
    candidate = B * R3 .* cos(2.0*pi*R) .* (best - leader) - best;
end
candidate = bound_position(candidate, lb, ub);
end

function distance = mean_distance_to_leaders(position, leaders)
    delta = leaders - position;
    distance_squared = sum(delta.^2, 2);
    distances = sqrt(distance_squared);
    distance = mean(distances);
    distance = max(distance, eps);
end

function bounded = bound_position(position, lb, ub)
    above_lower_bound = max(position, lb);
    bounded = min(above_lower_bound, ub);
    invalid = ~isfinite(bounded);
    bounded(invalid) = 0.5 * (lb(invalid) + ub(invalid));
end

function features = build_pair_features(candidates, reference, best, ...
        lb, span, progress)
    candidate_norm = (candidates - lb) ./ span;
    reference_norm = (reference - lb) ./ span;
    best_norm = (best - lb) ./ span;
    delta_reference = candidate_norm - reference_norm;
    delta_best = candidate_norm - best_norm;
    guide = best_norm - reference_norm;
    step_norm = sqrt(sum(delta_reference.^2, 2));
    best_distance = sqrt(sum(delta_best.^2, 2));
    guide_norm = norm(guide);
    denominator = max(step_norm * guide_norm, 1.0e-12);
    alignment = sum(delta_reference .* guide, 2) ./ denominator;
    features = [delta_reference, delta_best, ...
        repmat(progress, size(candidates,1), 1), ...
        step_norm / sqrt(size(candidates,2)), ...
        best_distance / sqrt(size(candidates,2)), alignment];
    features(~isfinite(features)) = 0.0;
end
%%初始化archive
function archive = initialize_archive(archive_capacity, feature_count)
% 输入：archive_capacity 是最多保存的样本条数；feature_count 是每条样本的特征数。
    archive.X = zeros(archive_capacity, feature_count);
    archive.y = zeros(archive_capacity, 1);
    archive.count = 0;
    archive.next = 1;
end

function archive = archive_add(archive, sample_features, sample_labels)
%输入：archive:当前的环形样本档案; sample_features:本次要存入的候选特征;sample_labels:对应的真实 0/1 标签
%输出：archive：写入新样本后的档案
    sample_features = double(sample_features);
    sample_labels = double(sample_labels(:));%转化为双精度
    valid = all(isfinite(sample_features), 2) & isfinite(sample_labels);
    sample_features = sample_features(valid,:);
    sample_labels = sample_labels(valid);
for row = 1:size(sample_features,1)
    archive.X(archive.next,:) = sample_features(row,:);
    archive.y(archive.next) = sample_labels(row);
    archive.next = archive.next + 1;
    if archive.next > size(archive.X,1)
        archive.next = 1;
    end
    archive.count = min(archive.count + 1, size(archive.X,1));
end
end

function network = initialize_pairnet(feature_count, net_cfg)
    scale1 = sqrt(2.0 / feature_count);
    scale2 = sqrt(2.0 / net_cfg.hidden_size);
    network.W1 = randn(feature_count, net_cfg.hidden_size) * scale1;
    network.b1 = zeros(1, net_cfg.hidden_size);
    network.W2 = randn(net_cfg.hidden_size, 1) * scale2;
    network.b2 = 0.0;
end

function [network, accuracy, trained] = update_pairnet( ...
        network, archive, network_state, iteration, net_cfg)
% network_state 接收主函数传入的角色专用 RandStream，继续传给训练或测评。
% rand/randi/randperm 会推进该对象的内部状态，无需作为输出再次返回。
accuracy = NaN;
trained = 0;
if archive.count < net_cfg.minimum_samples
    return;
end
if mod(iteration, net_cfg.train_interval) == 0
    [network, accuracy] = train_pairnet(network, archive, net_cfg, network_state);
    trained = 1;
else
    accuracy = pairnet_accuracy(network, archive, 96, network_state);
end
end

function [selected, selected_by_network] = ...
        select_candidate(network, features, archive, accuracy, ...
        network_state, net_cfg)
% network_state 接收该角色的随机流，用于本次门控和随机候选选择。
probability = 0.0;
if archive.count >= net_cfg.minimum_samples
    probability = gated_probability(accuracy, net_cfg);
end
selected_by_network = rand(network_state) < probability;
if selected_by_network
    raw_scores = pairnet_forward(network, features);
    candidate_scores = stable_sigmoid(raw_scores);
    [~, selected] = max(candidate_scores);
else
    selected = randi(network_state, size(features,1));
end
end

function raw_scores = pairnet_forward(network, input_features)
hidden = tanh(input_features * network.W1 + network.b1);
raw_scores = hidden * network.W2 + network.b2;
end

function [network, accuracy] = train_pairnet(network, archive, net_cfg, network_state)
%network：网络，前一个代表训练后的网络，后面一个代表训练前网络；accuracy：准确率；
%archive：档案；
% net_cfg：配置；包括更新次数、每批样本数、学习率、L2 系数和梯度裁剪上限。
% network_state：主函数创建的角色专用 RandStream，由本函数传给抽样函数。
[archive_features, archive_labels] = archive_values(archive);

for epoch = 1:net_cfg.epochs
    selected = balanced_indices(archive_labels, net_cfg.pairs_per_epoch, network_state);
    batch = archive_features(selected,:);
    target = archive_labels(selected);
    hidden = tanh(batch * network.W1 + network.b1);
    raw_scores = hidden * network.W2 + network.b2;
    batch_scores = stable_sigmoid(raw_scores);
    delta = (batch_scores - target) / numel(target);
    gradW2 = hidden' * delta + net_cfg.l2 * network.W2;
    gradb2 = sum(delta);
    gradHidden = delta * network.W2';
    gradZ = gradHidden .* (1.0 - hidden.^2);
    gradW1 = batch' * gradZ + net_cfg.l2 * network.W1;
    gradb1 = sum(gradZ, 1);
    [clipped_gradW1, clipped_gradb1, clipped_gradW2, clipped_gradb2] = clip_gradients( ...
        gradW1, gradb1, gradW2, gradb2, net_cfg.gradient_clip);
    network.W1 = network.W1 - net_cfg.learning_rate * clipped_gradW1;
    network.b1 = network.b1 - net_cfg.learning_rate * clipped_gradb1;
    network.W2 = network.W2 - net_cfg.learning_rate * clipped_gradW2;
    network.b2 = network.b2 - net_cfg.learning_rate * clipped_gradb2;
end
accuracy = pairnet_accuracy(network, archive, 128, network_state);
end

function accuracy = pairnet_accuracy(network, archive, sample_count, network_state)
[archive_features, archive_labels] = archive_values(archive);
    if isempty(archive_features)
        accuracy = NaN;
        return;
    end
    selected = balanced_indices(archive_labels, sample_count, network_state);
    sample_features = archive_features(selected,:);
    raw_scores = pairnet_forward(network, sample_features);
    sample_scores = stable_sigmoid(raw_scores);
    predicted_labels = sample_scores >= 0.5;
    actual_labels = logical(archive_labels(selected));
    accuracy = mean(predicted_labels == actual_labels);
end

function selected = balanced_indices(labels, sample_count, network_state)
%labels	档案中所有有效样本的真实 0/1 标签
%sample_count	这次要抽多少条，例如训练时为 128。
%network_state：由主函数创建并逐层传入的 RandStream，用于抽样和打乱顺序。
%输出：selected 是抽中的档案行号，不是标签值或外层候选编号。
    positive = find(labels >= 0.5);
    negative = find(labels < 0.5);
if isempty(positive) || isempty(negative)
    %isempty(positive) 表示没有标签为 1 的样本；isempty(negative) 表示没有标签为 0 的样本；|| 是“或者”
    selected = randi(network_state, numel(labels), sample_count, 1);
    % randi 的第一个参数指定本角色的随机流。
    return;
end
    positive_count = floor(sample_count / 2);
    negative_count = sample_count - positive_count;
    positive_draws = randi(network_state, numel(positive), positive_count, 1);
    negative_draws = randi(network_state, numel(negative), negative_count, 1);
    selected = [positive(positive_draws); negative(negative_draws)];
    shuffle_order = randperm(network_state, numel(selected));
    selected = selected(shuffle_order);
end

function [archive_features, archive_labels] = archive_values(archive)
%输入：archive：样本档案；   输出：archive_features:有效样本的特征;archive_labels:对应的真实标签
if archive.count < size(archive.X,1)
%archive.count：记录目前真正写入了多少条；
    archive_features = archive.X(1:archive.count,:);
    archive_labels = archive.y(1:archive.count);
else
    archive_features = archive.X;
    archive_labels = archive.y;
end
end

function sigmoid_scores = stable_sigmoid(raw_scores)
    % 把网络输出的原始分数转换成 0 到 1 之间的候选评分。
    upper_bounded_scores = min(raw_scores, 35.0);%确定上限
    clamped_scores = max(upper_bounded_scores, -35.0);%确定下限
    sigmoid_scores = 1.0 ./ (1.0 + exp(-clamped_scores));%计算网络评分，不调用真实目标函数
end

function [clipped_gradW1, clipped_gradb1, clipped_gradW2, clipped_gradb2] = ...
        clip_gradients(gradW1, gradb1, gradW2, gradb2, gradient_limit)
    gradient_norm = sqrt(sum(gradW1(:).^2) + sum(gradb1(:).^2) + ...
        sum(gradW2(:).^2) + sum(gradb2(:).^2));
    clipped_gradW1 = gradW1;
    clipped_gradb1 = gradb1;
    clipped_gradW2 = gradW2;
    clipped_gradb2 = gradb2;
if gradient_norm > gradient_limit
    scale = gradient_limit / gradient_norm;
    clipped_gradW1 = gradW1 * scale;
    clipped_gradb1 = gradb1 * scale;
    clipped_gradW2 = gradW2 * scale;
    clipped_gradb2 = gradb2 * scale;
end
end

function probability = gated_probability(accuracy, net_cfg)
if ~isfinite(accuracy) || accuracy < net_cfg.minimum_accuracy
    probability = 0.0;
    return;
end
scaled = (accuracy - net_cfg.minimum_accuracy) / ...
    max(1.0e-12, 0.75 - net_cfg.minimum_accuracy);
nonnegative_scaled = max(0.0, scaled);
probability = min(net_cfg.maximum_network_probability, nonnegative_scaled);
end

function stats = initialize_stats(maxIter)
    stats.network_selection_count = 0;
    stats.random_selection_count = 0;
    stats.training_events = 0;
    stats.selected_candidates = 0;
    stats.selected_improvements = 0;
    stats.accuracy = nan(maxIter, 1);
end

function stats = count_selection(stats, selected_by_network)
if selected_by_network
    stats.network_selection_count = stats.network_selection_count + 1;
else
    stats.random_selection_count = stats.random_selection_count + 1;
end
end

function output = finalize_stats(stats, archive)
    output = stats;
    valid_accuracy = stats.accuracy(isfinite(stats.accuracy));
if isempty(valid_accuracy)
    output.mean_validation_accuracy = NaN;
else
    output.mean_validation_accuracy = mean(valid_accuracy);
end
output.selected_improvement_rate = stats.selected_improvements / ...
    max(1, stats.selected_candidates);
output.archive_count = archive.count;
end

function [first_after_swap, second_after_swap] = swap_rows( ...
        first_before_swap, second_before_swap)
    first_after_swap = second_before_swap;
    second_after_swap = first_before_swap;
end

function [first_after_swap, second_after_swap] = swap_scalars( ...
        first_before_swap, second_before_swap)
    first_after_swap = second_before_swap;
    second_after_swap = first_before_swap;
end

function network_state = clone_network_stream()
% 输入：无。输出：network_state，一个复制当前全局随机流状态的 RandStream。
    global_stream = RandStream.getGlobalStream;
    network_state = RandStream(global_stream.Type, 'Seed', global_stream.Seed);
    network_state.NormalTransform = global_stream.NormalTransform;
    network_state.Antithetic = global_stream.Antithetic;
    network_state.FullPrecision = global_stream.FullPrecision;
    network_state.State = global_stream.State;
end
