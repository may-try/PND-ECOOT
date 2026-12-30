function variants = pairnet_ablation_variants()
% The 12 explicitly agreed variants. Order is stable in saved results.
variants = struct('name', {}, 'function_name', {}, 'mode', {});
variants(1) = struct('name', 'COOT', 'function_name', 'PairNet_ablation_COOT', 'mode', 'coot_source');
variants(2) = struct('name', 'ECOOT', 'function_name', 'PairNet_ablation_ECOOT', 'mode', 'ecoot_source');
variants(3) = struct('name', 'COOT_QI', 'function_name', 'PairNet_ablation_COOT_QI', 'mode', 'coot_qi');
variants(4) = struct('name', 'PairNet_dual', 'function_name', 'PairNet_ablation_Full', 'mode', 'full');
variants(5) = struct('name', 'PairNet_random', 'function_name', 'PairNet_ablation_Random', 'mode', 'random');
variants(6) = struct('name', 'PairNet_follower_only', 'function_name', 'PairNet_ablation_FollowerOnly', 'mode', 'follower_only');
variants(7) = struct('name', 'PairNet_leader_only', 'function_name', 'PairNet_ablation_LeaderOnly', 'mode', 'leader_only');
variants(8) = struct('name', 'PairNet_COOT_weights', 'function_name', 'PairNet_ablation_COOTWeights', 'mode', 'coot_weights');
variants(9) = struct('name', 'PairNet_no_QI', 'function_name', 'PairNet_ablation_NoQI', 'mode', 'no_qi');
variants(10) = struct('name', 'PairNet_random_no_QI', 'function_name', 'PairNet_ablation_Random_NoQI', 'mode', 'random_no_qi');
variants(11) = struct('name', 'PairNet_uniform_init', 'function_name', 'PairNet_ablation_UniformInit', 'mode', 'uniform_init');
variants(12) = struct('name', 'PairNet_no_dropout', 'function_name', 'PairNet_ablation_NoDrop', 'mode', 'no_dropout');
end
