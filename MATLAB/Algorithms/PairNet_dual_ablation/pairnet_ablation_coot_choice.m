function selected = pairnet_ablation_coot_choice(draw, follower_index)
% Match raw COOT's probabilities; its first follower has no chain move.
if ~(isscalar(draw) && isfinite(draw) && draw >= 0 && draw < 1)
    error('PairNetAblation:InvalidDraw', 'Draw must be in [0,1).');
end
if draw < 0.5
    selected = 1;
elseif follower_index > 1 && draw < 0.75
    selected = 2;
else
    selected = 3;
end
end
