function [convergence, best_solution, best_fitness, diagnostics] = ...
    PairNet_dual_ablation_core(N, maxIter, lb, ub, dim, fobj, func_num, mode, observer)
% Isolated ablations of the existing MATLAB PairNet_dual. Original unchanged.
if nargin < 8, mode = 'full'; end
if nargin < 9, observer = []; end
options.follower_network = true;
options.leader_network = true;
options.lhs_initialization = true;
options.dropout = true;
options.quadratic = true;
options.coot_weights = false;
switch mode
    case 'full'
    case 'random'
        options.follower_network = false; options.leader_network = false;
    case 'follower_only'
        options.leader_network = false;
    case 'leader_only'
        options.follower_network = false;
    case 'coot_weights'
        options.follower_network = false; options.leader_network = false;
        options.coot_weights = true;
    case 'no_qi'
        options.quadratic = false;
    case 'random_no_qi'
        options.follower_network = false; options.leader_network = false;
        options.quadratic = false;
    case 'uniform_init'
        options.lhs_initialization = false;
    case 'no_dropout'
        options.dropout = false;
    otherwise
        error('PairNetAblation:UnknownMode', 'Unknown ablation mode: %s', mode);
end
follower_operator_selections = zeros(1, 3);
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

% 按约 10% 分配领导者，同时保证两类角色都至少有一个个体。
leader_count = min(N - 1, max(1, ceil(0.10 * N)));
follower_count = N - leader_count;
span = ub - lb;
% q 是满足距离条件后的掉队触发概率；d 同时控制距离阈值和扰动幅度。
q = 0.30;
if ~options.dropout, q = 0.0; end
d = 0.10;

% 两个网络结构相同但参数、训练档案及随机流彼此独立。
% minimum_samples 是档案启用门槛；train_interval 以迭代编号计数。
% 0.55 是选点门控的最低准确率，网络选点概率最多为 0.90。
net_cfg.hidden_size = min(32, max(12, dim));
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

% 网络初始化先使用全局随机流，再各自复制一个流供训练与选点使用；
% 最后恢复搜索流状态，避免额外的网络随机采样改变后续搜索随机序列。
search_state = rng;
% 特征 = 两组 dim 维差向量 + 进度、步长、最优解距离、方向一致性。
pair_feature_size = 2 * dim + 4;
follower_network = initialize_pairnet(pair_feature_size, net_cfg);
follower_network_state = clone_network_stream();
leader_network = initialize_pairnet(pair_feature_size, net_cfg);
leader_network_state = clone_network_stream();
rng(search_state);

% 跟随者以拉丁超立方采样初始化，领导者均匀随机初始化。
% 目标函数统一接收列向量，所以 evaluate_rows 按行逐个调用 fobj。
if options.lhs_initialization
    follower_pos = lhsdesign(follower_count, dim) .* span + lb;
else
    follower_pos = rand(follower_count, dim) .* span + lb;
end
leader_pos = rand(leader_count, dim) .* span + lb;
follower_fit = evaluate_rows(follower_pos, fobj, func_num);
leader_fit = evaluate_rows(leader_pos, fobj, func_num);
[best_fitness, best_solution] = population_best( ...
    follower_pos, follower_fit, leader_pos, leader_fit);

% 环形档案只保存已真实评价的被选候选及其二元改善标签。
% 未被选中的候选没有真实适应度，不能加入监督训练。
follower_archive = initialize_archive( ...
    net_cfg.archive_capacity, pair_feature_size);
leader_archive = initialize_archive( ...
    net_cfg.archive_capacity, pair_feature_size);

% 第 1 个曲线点对应初始化后的最优值；maxIter=1 时不进入迭代循环。
convergence = repmat(best_fitness, 1, maxIter);
follower_stats = initialize_stats(maxIter);
leader_stats = initialize_stats(maxIter);

if ~isempty(observer), observer(1, best_solution, best_fitness); end
for iteration = 2:maxIter
    % ECOOT 原有的随迭代线性变化系数，A 用于跟随者随机移动，
    % B 用于领导者围绕历史最优解的候选生成。
    B = 2.0 - iteration / maxIter;
    A = 1.0 - iteration / maxIter;
    progress = iteration / maxIter;

    % 用上一轮及更早积累的跟随者样本更新网络；本轮新样本稍后才入档。
    % accuracy 来自当前档案的抽样准确率，并非独立留出集的验证准确率。
    [follower_network, follower_network_state, follower_accuracy, trained] = ...
        update_pairnet(follower_network, follower_archive, ...
        follower_network_state, iteration, net_cfg, options.follower_network);
    follower_stats.accuracy(iteration) = follower_accuracy;
    follower_stats.training_events = follower_stats.training_events + trained;

    % 跟随者按索引顺序更新，因此 i>1 时 previous_position 是本轮已更新的前一只。
    % 首只跟随者没有前驱，改用其关联领导者作为链式移动的参考点。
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

        % 门控先决定用网络或随机选取，再从 3 个候选中选出唯一待评价点。
        if options.coot_weights
            % Match select_candidate's gate draw, then change only the CDF.
            rand(follower_network_state);
            selected = pairnet_ablation_coot_choice(rand(follower_network_state), i);
            selected_by_network = false;
        else
            [selected, selected_by_network, follower_network_state] = ...
                select_candidate(follower_network, features, follower_archive, ...
                follower_accuracy, follower_network_state, net_cfg, ...
                options.follower_network);
        end
        follower_operator_selections(selected) = follower_operator_selections(selected) + 1;
        follower_stats = count_selection( ...
            follower_stats, selected_by_network);

        selected_position = candidates(selected,:);
        selected_fitness = feval(fobj, selected_position', func_num);
        % 只以移动前的该跟随者适应度作为标签基准，与领导者标签不同。
        improved_follower = selected_fitness < old_fitness;
        follower_stats.selected_candidates = ...
            follower_stats.selected_candidates + 1;
        follower_stats.selected_improvements = ...
            follower_stats.selected_improvements + double(improved_follower);
        follower_archive = archive_add(follower_archive, ...
            features(selected,:), improved_follower);

        % 沿用 ECOOT 的位置更新方式：即使新点更差，跟随者仍移动到新点。
        follower_pos(i,:) = selected_position;
        follower_fit(i) = selected_fitness;
    end

    % 若跟随者优于其关联领导者，交换位置和适应度；然后刷新历史最优。
    % 交换不会增加目标函数评价次数。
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

    % 领导者网络只从领导者档案学习；跟随者的标签不会混入此处。
    [leader_network, leader_network_state, leader_accuracy, trained] = ...
        update_pairnet(leader_network, leader_archive, ...
        leader_network_state, iteration, net_cfg, options.leader_network);
    leader_stats.accuracy(iteration) = leader_accuracy;
    leader_stats.training_events = leader_stats.training_events + trained;

    % 五个领导者候选是同一随机更新公式的五次独立抽样，
    % 并非五种不同的领导者算子；最终也只评价其中一个。
    for i = 1:leader_count
        candidates = zeros(leader_candidate_count, dim);
        for c = 1:leader_candidate_count
            candidates(c,:) = make_leader_candidate( ...
                leader_pos(i,:), best_solution, B, lb, ub, dim);
        end
        features = build_pair_features(candidates, leader_pos(i,:), ...
            best_solution, lb, span, progress);
        [selected, selected_by_network, leader_network_state] = ...
            select_candidate(leader_network, features, leader_archive, ...
            leader_accuracy, leader_network_state, net_cfg, options.leader_network);
        leader_stats = count_selection(leader_stats, selected_by_network);
        candidate = candidates(selected,:);
        candidate_fit = feval(fobj, candidate', func_num);
        % 领导者候选需打破当前全局纪录才记为正样本，不只与本领导者比较。
        improved_global = candidate_fit < best_fitness;
        leader_stats.selected_candidates = ...
            leader_stats.selected_candidates + 1;
        leader_stats.selected_improvements = ...
            leader_stats.selected_improvements + double(improved_global);
        leader_archive = archive_add(leader_archive, ...
            features(selected,:), improved_global);
        if improved_global
            % 保存原历史最优到该领导者；新候选成为单独维护的历史最优。
            % 这里没有把新候选直接写进 leader_pos(i,:) 。
            leader_fit(i) = best_fitness;
            leader_pos(i,:) = best_solution;
            best_fitness = candidate_fit;
            best_solution = candidate;
        end
    end

    population = [follower_pos; leader_pos];
    if options.quadratic
        [best_fitness, best_solution] = pairnet_ablation_quadratic( ...
            population, best_solution, best_fitness, lb, ub, fobj, func_num);
    else
        % Strict QI ablation: keep the original N population reevaluations.
        evaluate_rows(population, fobj, func_num);
    end
    convergence(iteration) = best_fitness;
    if ~isempty(observer), observer(iteration, best_solution, best_fitness); end
end

% 汇总诊断信息。两类 selected_improvements 的基准不同，合并比例
% 只是按候选数量加权的观测指标，不应解读为单一目标的改善概率。
diagnostics.mode = mode;
diagnostics.options = options;
diagnostics.follower_operator_selections = follower_operator_selections;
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
% 字段沿用既有接口名称；此准确率是档案内抽样结果，而非独立验证集结果。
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

% 将标量边界复制到各维，或验证已有向量长度为 dim。
% 统一输出 1×dim 行向量，便于与种群矩阵逐行运算。
function values = expand_bound(values, dim, name)
values = double(values(:)');
if isscalar(values)
    values = repmat(values, 1, dim);
elseif numel(values) ~= dim
    error('PairNet_dual:InvalidBounds', ...
        '%s must be scalar or contain dim elements.', name);
end
end

% 按行评价候选矩阵；fobj 的输入使用 dim×1 列向量。
% 本函数对 X 的每一行都调用一次真实目标函数，不做缓存。
function fit = evaluate_rows(X, fobj, func_num)
fit = zeros(size(X,1), 1);
for row = 1:size(X,1)
    fit(row) = feval(fobj, X(row,:)', func_num);
end
end

% 从初始跟随者 A 和领导者 B 中找出全局最优及其位置。
function [best_fit, best_pos] = population_best(A, Af, B, Bf)
[best_fit, index] = min([Af; Bf]);
all_positions = [A; B];
best_pos = all_positions(index,:);
end

% 只有出现严格更优的真实适应度时才刷新历史最优；相等时保持原解。
function [best_fit, best_pos] = update_best(best_fit, best_pos, X, fit)
[candidate_fit, index] = min(fit);
if candidate_fit < best_fit
    best_fit = candidate_fit;
    best_pos = X(index,:);
end
end

% 为一名跟随者生成 3×dim 候选矩阵，不在此处评价适应度。
% 第 1 行：围绕其关联领导者振荡的跟随移动。
% 第 2 行：与前一名已更新跟随者取中点；首只跟随者使用领导者。
% 第 3 行：满足距离门槛后以 q 概率掉队，否则向均匀随机点 Q 移动。
function candidates = make_follower_candidates(current, previous, leader, ...
        leaders, A, q, d, lb, ub, dim)
% 原 ECOOT 风格的随机系数有两种形态：整个向量共用一个值，
% 或每个维度独立抽样；两种情况各占约一半。
if rand < 0.5
    R = -1.0 + 2.0 * rand;
    R1 = rand;
else
    R = -1.0 + 2.0 * rand(1, dim);
    R1 = rand(1, dim);
end

candidates = zeros(3, dim);
% 跟随项的中心在 leader，位移方向由 leader-current 给出。
candidates(1,:) = 2.0 * R1 .* cos(2.0*pi*R) .* ...
    (leader - current) + leader;
% 链式开发项不再抽样随机系数。
candidates(2,:) = 0.5 * (current + previous);

% 掉队条件比较“当前解到关联领导者的距离”和“到全体领导者的
% 平均距离乘 d”；因此 q 不是无条件掉队概率。
distance = norm(current - leader);
if distance > d * mean_distance_to_leaders(current, leaders) && rand < q
    candidates(3,:) = current + (rand(1, dim) - 0.5) * d * distance;
else
    % 未掉队时利用衰减系数 A 向边界内的随机目标 Q 靠近。
    target = rand(1, dim) .* (ub - lb) + lb;
    candidates(3,:) = current + A * R1 .* (target - current);
end
% 所有候选先做逐维边界裁剪，再送给网络比较。
for row = 1:size(candidates,1)
    candidates(row,:) = bound_position(candidates(row,:), lb, ub);
end
end

% 用 ECOOT 领导者更新式生成一次随机候选；主流程调用五次。
% 两条分支分别在振荡项后加上或减去当前历史最优位置。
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

% 计算当前跟随者到所有领导者的欧氏距离平均值。
% eps 避免所有位置完全重合时，后续阈值退化为严格的 0。
function distance = mean_distance_to_leaders(position, leaders)
delta = leaders - position;
distance = mean(sqrt(sum(delta.^2, 2)));
distance = max(distance, eps);
end

% 将每个坐标裁剪到 [lb,ub]；仍非有限的分量以区间中点替代。
function bounded = bound_position(position, lb, ub)
bounded = min(max(position, lb), ub);
invalid = ~isfinite(bounded);
bounded(invalid) = 0.5 * (lb(invalid) + ub(invalid));
end

% 对每个候选构造一行 2*dim+4 维特征，不调用 fobj。
% 先以搜索区间宽度归一化坐标，减少不同变量量纲的直接影响。
% 两组向量分别是“候选-当前参考解”和“候选-历史最优解”；
% 四个标量依次为搜索进度、相对步长、距历史最优解的距离、
% 与“参考解指向历史最优解”方向的余弦一致性。
% 这里的 pair 指候选与参考位置的配对特征，并非候选之间两两对比。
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
% 若候选不移动或参考位置等于最优位置，分母下限会令 alignment 为 0。
alignment = sum(delta_reference .* guide, 2) ./ denominator;
features = [delta_reference, delta_best, ...
    repmat(progress, size(candidates,1), 1), ...
    step_norm / sqrt(size(candidates,2)), ...
    best_distance / sqrt(size(candidates,2)), alignment];
features(~isfinite(features)) = 0.0;
end

% 固定容量的监督样本环形档案：X 存特征，y 存 0/1 改善标签。
% count 为当前有效样本数，next 指向下一次写入位置。
function archive = initialize_archive(capacity, feature_count)
archive.X = zeros(capacity, feature_count);
archive.y = zeros(capacity, 1);
archive.count = 0;
archive.next = 1;
end

% 只接收有限特征和标签；写满后覆盖最早存入的样本。
% 主流程每次只传入一个已评价候选，但接口支持一次传入多行。
function archive = archive_add(archive, X, y)
X = double(X);
y = double(y(:));
valid = all(isfinite(X), 2) & isfinite(y);
X = X(valid,:);
y = y(valid);
for row = 1:size(X,1)
    archive.X(archive.next,:) = X(row,:);
    archive.y(archive.next) = y(row);
    archive.next = archive.next + 1;
    if archive.next > size(archive.X,1)
        archive.next = 1;
    end
    archive.count = min(archive.count + 1, size(archive.X,1));
end
end

% 两层前馈二分类网络：input_size → tanh 隐层 → 单个 logit。
% sigmoid 在预测/训练时另行调用；此处只初始化权重与零偏置。
function network = initialize_pairnet(input_size, cfg)
scale1 = sqrt(2.0 / input_size);
scale2 = sqrt(2.0 / cfg.hidden_size);
network.W1 = randn(input_size, cfg.hidden_size) * scale1;
network.b1 = zeros(1, cfg.hidden_size);
network.W2 = randn(cfg.hidden_size, 1) * scale2;
network.b2 = 0.0;
end

% 未达到 minimum_samples 时保持网络不变，并返回 NaN 准确率。
% 达标后每隔 train_interval 轮训练一次；其他轮仍在档案中抽样测准确率。
% 该准确率不是独立验证集指标；若刚达样本门槛却尚未到训练轮，
% 当前初始网络也可能先被测量，门控随后可能使用它。
function [network, network_state, accuracy, trained] = update_pairnet( ...
        network, archive, network_state, iteration, cfg, enabled)
accuracy = NaN;
trained = 0;
if ~enabled || archive.count < cfg.minimum_samples
    return;
end
if mod(iteration, cfg.train_interval) == 0
    [network, accuracy] = train_pairnet(network, archive, cfg, network_state);
    trained = 1;
else
    accuracy = pairnet_accuracy(network, archive, 96, network_state);
end
end

% 根据档案规模和准确率计算门控概率，选择一次网络或随机策略。
% 网络策略取预测改善概率最大的候选；随机策略均匀抽取候选索引。
% 两种策略都仅选择候选，不在这里评价真实目标函数。
function [selected, selected_by_network, network_state] = ...
        select_candidate(network, features, archive, accuracy, ...
        network_state, cfg, enabled)
probability = 0.0;
if enabled && archive.count >= cfg.minimum_samples
    probability = gated_probability(accuracy, cfg);
end
selected_by_network = rand(network_state) < probability;
if selected_by_network
    scores = stable_sigmoid(pairnet_forward(network, features));
    [~, selected] = max(scores);
else
    selected = randi(network_state, size(features,1));
end
end

% 前向传播返回未过 sigmoid 的 logit；每一行对应一个候选。
function scores = pairnet_forward(network, X)
hidden = tanh(X * network.W1 + network.b1);
scores = hidden * network.W2 + network.b2;
end

% 从档案重采样小批量，用二元交叉熵的梯度更新网络。
% 正负样本都有时按约 1:1 抽取；抽样可重复，epoch 不等于遍历档案。
% W1/W2 加 L2 项，偏置不加；所有梯度联合裁剪后做固定学习率更新。
function [network, accuracy] = train_pairnet(network, archive, cfg, network_state)
[X, y] = archive_values(archive);
for epoch = 1:cfg.epochs
    selected = balanced_indices(y, cfg.pairs_per_epoch, network_state);
    batch = X(selected,:);
    target = y(selected);
    hidden = tanh(batch * network.W1 + network.b1);
    probability = stable_sigmoid(hidden * network.W2 + network.b2);
    % sigmoid + 二元交叉熵对 logit 的梯度为 probability-target。
    delta = (probability - target) / numel(target);
    gradW2 = hidden' * delta + cfg.l2 * network.W2;
    gradb2 = sum(delta);
    gradHidden = delta * network.W2';
    gradZ = gradHidden .* (1.0 - hidden.^2);
    gradW1 = batch' * gradZ + cfg.l2 * network.W1;
    gradb1 = sum(gradZ, 1);
    [gradW1, gradb1, gradW2, gradb2] = clip_gradients( ...
        gradW1, gradb1, gradW2, gradb2, cfg.gradient_clip);
    network.W1 = network.W1 - cfg.learning_rate * gradW1;
    network.b1 = network.b1 - cfg.learning_rate * gradb1;
    network.W2 = network.W2 - cfg.learning_rate * gradW2;
    network.b2 = network.b2 - cfg.learning_rate * gradb2;
end
% 训练后仍从同一档案抽样测量准确率，不能当作独立泛化准确率。
accuracy = pairnet_accuracy(network, archive, 128, network_state);
end

% 在当前档案上抽样计算 0.5 阈值的分类正确率。
% 此样本可能与训练样本重合；历史 diagnostics 字段虽称 validation，
% 实际没有训练/验证集隔离。
function accuracy = pairnet_accuracy(network, archive, sample_count, network_state)
[X, y] = archive_values(archive);
if isempty(X)
    accuracy = NaN;
    return;
end
selected = balanced_indices(y, sample_count, network_state);
probability = stable_sigmoid(pairnet_forward(network, X(selected,:)));
predicted = probability >= 0.5;
accuracy = mean(predicted == logical(y(selected)));
end

% 有两类标签时各抽约一半；只有单一类别时从全部档案抽取。
% randi 为有放回抽样，最后打乱正负样本的排列。
function selected = balanced_indices(labels, sample_count, network_state)
positive = find(labels >= 0.5);
negative = find(labels < 0.5);
if isempty(positive) || isempty(negative)
    selected = randi(network_state, numel(labels), sample_count, 1);
    return;
end
positive_count = floor(sample_count / 2);
negative_count = sample_count - positive_count;
selected = [positive(randi(network_state, numel(positive), positive_count, 1)); ...
    negative(randi(network_state, numel(negative), negative_count, 1))];
selected = selected(randperm(network_state, numel(selected)));
end

% 只返回档案中的有效行；写满后所有容量位置均为有效样本。
function [X, y] = archive_values(archive)
if archive.count < size(archive.X,1)
    X = archive.X(1:archive.count,:);
    y = archive.y(1:archive.count);
else
    X = archive.X;
    y = archive.y;
end
end

% 限制 logit 范围，避免 exp 在极端输入下溢出或上溢。
function value = stable_sigmoid(value)
value = max(min(value, 35.0), -35.0);
value = 1.0 ./ (1.0 + exp(-value));
end

% 以全部权重和偏置梯度组成的整体 L2 范数做统一比例裁剪。
function [g1, gb1, g2, gb2] = clip_gradients(g1, gb1, g2, gb2, limit)
norm_value = sqrt(sum(g1(:).^2) + sum(gb1(:).^2) + ...
    sum(g2(:).^2) + sum(gb2(:).^2));
if norm_value > limit
    scale = limit / norm_value;
    g1 = g1 * scale;
    gb1 = gb1 * scale;
    g2 = g2 * scale;
    gb2 = gb2 * scale;
end
end

% 准确率低于 0.55 或为 NaN 时不用网络；从 0.55 到 0.75 线性增大
% 网络选点概率，并以 maximum_network_probability（当前 0.90）封顶。
% 函数只给“采用网络策略”的概率，不是某个候选改善的预测概率。
function probability = gated_probability(accuracy, cfg)
if ~isfinite(accuracy) || accuracy < cfg.minimum_accuracy
    probability = 0.0;
    return;
end
scaled = (accuracy - cfg.minimum_accuracy) / ...
    max(1.0e-12, 0.75 - cfg.minimum_accuracy);
probability = min(cfg.maximum_network_probability, max(0.0, scaled));
end

% 分别记录网络/随机选点次数、训练次数、选中候选数和正标签数。
% accuracy 按迭代存储；未达到档案门槛时保持 NaN。
function stats = initialize_stats(maxIter)
stats.network_selection_count = 0;
stats.random_selection_count = 0;
stats.training_events = 0;
stats.selected_candidates = 0;
stats.selected_improvements = 0;
stats.accuracy = nan(maxIter, 1);
end

% 每个被选候选只计入网络或随机策略中的一种。
function stats = count_selection(stats, selected_by_network)
if selected_by_network
    stats.network_selection_count = stats.network_selection_count + 1;
else
    stats.random_selection_count = stats.random_selection_count + 1;
end
end

% 只对有限准确率取平均；如果从未达到样本门槛，结果为 NaN。
% selected_improvement_rate 的分母为实际已评价的被选候选数。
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

% 在领导者与跟随者之间交换一整行位置。
function [a, b] = swap_rows(a, b)
temporary = a;
a = b;
b = temporary;
end

% 与位置交换同步，交换对应的两个适应度标量。
function [a, b] = swap_scalars(a, b)
temporary = a;
a = b;
b = temporary;
end

% 从当前全局流复制类型、种子、属性和内部状态，供网络独立抽样。
% 调用者在两个网络初始化后恢复搜索流，网络后续采样不推进搜索流。
function stream = clone_network_stream()
global_stream = RandStream.getGlobalStream;
stream = RandStream(global_stream.Type, 'Seed', global_stream.Seed);
stream.NormalTransform = global_stream.NormalTransform;
stream.Antithetic = global_stream.Antithetic;
stream.FullPrecision = global_stream.FullPrecision;
stream.State = global_stream.State;
end
