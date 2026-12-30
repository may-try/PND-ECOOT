function record = pairnet_ablation_run_one(cfg, variant, function_num, repetition, objective)
% One optimizer call. Count each requested candidate, including duplicates.
if nargin < 5, objective = @cec17_func; end
validateattributes(cfg.MaxEvaluations, {'numeric'}, {'scalar','integer','>=',1});
validateattributes(cfg.MaxIterations, {'numeric'}, {'scalar','integer','>=',1});
validateattributes(cfg.Dimension, {'numeric'}, {'scalar','integer','>=',1});
validateattributes(cfg.Population, {'numeric'}, {'scalar','integer','>=',2});
validateattributes(cfg.LowerBound, {'numeric'}, {'scalar','real','finite'});
validateattributes(cfg.UpperBound, {'numeric'}, {'scalar','real','finite','>',cfg.LowerBound});
assert(isa(objective, 'function_handle'), 'Objective must be a function handle.');
seed = cfg.BaseSeed + 1000 * function_num + repetition;
calls = 0; nonfiniteInputs = 0; outOfBounds = 0; nonfiniteValues = 0;
bestSeen = Inf; bestPosition = nan(1, cfg.Dimension);
completedIterations = 0;
iterationBest = nan(1, cfg.MaxIterations);
iterationReported = nan(1, cfg.MaxIterations);
iterationCalls = nan(1, cfg.MaxIterations);
improvementCalls = zeros(1, cfg.MaxEvaluations);
improvementFitness = nan(1, cfg.MaxEvaluations);
improvementCount = 0;
returnedFitness = NaN; returnedPosition = []; returnedCurve = []; diagnostics = struct();
status = 'ok'; errorID = ''; errorMessage = '';
rng(seed, 'twister');
started = tic;
try
    algorithm = str2func(variant.function_name);
    [returnedCurve, returnedPosition, returnedFitness, diagnostics] = algorithm( ...
        cfg.Population, cfg.MaxIterations, cfg.LowerBound, cfg.UpperBound, ...
        cfg.Dimension, @evaluate, function_num, @observe);
    if completedIterations ~= cfg.MaxIterations
        error('PairNetAblation:IncompleteIterations', 'Algorithm returned without all iteration callbacks.');
    end
catch err
    errorID = err.identifier;
    errorMessage = err.message;
    if strcmp(err.identifier, 'PairNetAblation:BudgetExceeded')
        status = 'budget_exhausted';
    else
        status = 'error';
    end
end
elapsed = toc(started);
if ~isfinite(bestSeen) && ~strcmp(status, 'error')
    status = 'error'; errorID = 'PairNetAblation:NoFiniteSolution';
    errorMessage = 'No finite objective value at an in-bounds finite position.';
end
record = struct('Function', function_num, 'Run', repetition, 'Algorithm', variant.name, ...
    'Mode', variant.mode, 'Seed', seed, 'Dimension', cfg.Dimension, ...
    'Population', cfg.Population, 'MaxIterations', cfg.MaxIterations, ...
    'MaxEvaluations', cfg.MaxEvaluations, 'BestFitness', bestSeen, ...
    'ErrorFromOptimum', bestSeen - 100*function_num, 'BestPosition', bestPosition, ...
    'AlgorithmReturnedFitness', returnedFitness, 'AlgorithmReturnedPosition', returnedPosition, ...
    'ElapsedSeconds', elapsed, 'Evaluations', calls, ...
    'CompletedIterations', completedIterations, ...
    'BudgetReached', strcmp(status, 'budget_exhausted'), ...
    'NonfiniteInputCalls', nonfiniteInputs, 'OutOfBoundsCalls', outOfBounds, ...
    'NonfiniteFitnessCalls', nonfiniteValues, 'Status', status, ...
    'ErrorID', errorID, 'ErrorMessage', errorMessage, ...
    'IterationBestSeen', iterationBest, 'IterationReported', iterationReported, ...
    'IterationEvaluations', iterationCalls, 'ReturnedCurve', returnedCurve, ...
    'ImprovementEvaluations', improvementCalls(1:improvementCount), ...
    'ImprovementFitness', improvementFitness(1:improvementCount), 'Diagnostics', diagnostics);

    function value = evaluate(x, number)
        if calls >= cfg.MaxEvaluations
            error('PairNetAblation:BudgetExceeded', 'Reached %d objective evaluations.', cfg.MaxEvaluations);
        end
        calls = calls + 1;
        finiteInput = all(isfinite(x(:)));
        inBounds = all(x(:) >= cfg.LowerBound & x(:) <= cfg.UpperBound);
        nonfiniteInputs = nonfiniteInputs + double(~finiteInput);
        outOfBounds = outOfBounds + double(finiteInput && ~inBounds);
        value = feval(objective, x, number);
        if ~(isnumeric(value) && isreal(value) && isscalar(value))
            error('PairNetAblation:InvalidObjectiveOutput', 'Objective must return one real numeric value.');
        end
        nonfiniteValues = nonfiniteValues + double(~isfinite(value));
        % Reporting uses the best actually evaluated valid search point.
        % Raw algorithm guidance and raw objective returns are left unchanged.
        if finiteInput && inBounds && isfinite(value) && value < bestSeen
            bestSeen = value; bestPosition = reshape(x, 1, []);
            improvementCount = improvementCount + 1;
            improvementCalls(improvementCount) = calls;
            improvementFitness(improvementCount) = value;
        end
    end

    function observe(iteration, unusedPosition, reportedFitness) %#ok<INUSD>
        completedIterations = iteration;
        iterationBest(iteration) = bestSeen;
        iterationReported(iteration) = reportedFitness;
        iterationCalls(iteration) = calls;
    end
end
