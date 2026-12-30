function result = summarize_PairNet_dual_ablation(result_dir)
% Rebuild tables/figures from per-run checkpoints without rerunning optimizers.
saved = load(fullfile(result_dir, 'configuration.mat'), 'cfg', 'variants');
cfg = saved.cfg; variants = saved.variants;
files = dir(fullfile(result_dir, 'runs', 'F*_R*_A*.mat'));
fields = {'Function','Run','AlgorithmIndex','Algorithm','Mode','Seed','Dimension', ...
    'Population','MaxIterations','MaxEvaluations','BestFitness','ErrorFromOptimum', ...
    'AlgorithmReturnedFitness','ElapsedSeconds','Evaluations','CompletedIterations', ...
    'BudgetReached','NonfiniteInputCalls','OutOfBoundsCalls','NonfiniteFitnessCalls', ...
    'Status','ErrorID','ErrorMessage','Workers','MathThreadsPerWorker'};
records = cell(numel(files),1);
flat = cell(numel(files),1);
for k = 1:numel(files)
    data = load(fullfile(files(k).folder, files(k).name), 'record');
    r = data.record;
    validate_record(r, cfg, variants);
    records{k} = r;
    for j = 1:numel(fields), row.(fields{j}) = r.(fields{j}); end
    row.FollowerNetworkSelections = diag_value(r, 'follower', 'network_selection_count');
    row.LeaderNetworkSelections = diag_value(r, 'leader', 'network_selection_count');
    row.FollowerImprovementRate = diag_value(r, 'follower', 'selected_improvement_rate');
    row.LeaderImprovementRate = diag_value(r, 'leader', 'selected_improvement_rate');
    row.FollowerTrainingEvents = diag_value(r, 'follower', 'training_events');
    row.LeaderTrainingEvents = diag_value(r, 'leader', 'training_events');
    flat{k} = row;
end
planned = numel(cfg.Functions)*cfg.Runs*numel(variants);
if isempty(flat)
    raw = cell2table(cell(0,numel(fields)), 'VariableNames', fields);
    writetable(raw, fullfile(result_dir,'raw_results.csv'), 'Encoding','UTF-8');
    result = struct('Completed',0,'Planned',planned,'Failed',0,'CompleteFunctions',0);
    save(fullfile(result_dir,'summary.mat'),'result','raw');
    fid = fopen(fullfile(result_dir,'summary.json'),'w','n','UTF-8');
    fprintf(fid,'%s',jsonencode(result)); fclose(fid);
    return;
end
raw = struct2table(vertcat(flat{:}));
for field = {'Algorithm','Mode','Status','ErrorID','ErrorMessage'}
    raw.(field{1}) = string(raw.(field{1}));
end
key = [raw.Function, raw.Run, raw.AlgorithmIndex];
if size(unique(key,'rows'),1) ~= height(raw)
    error('PairNetAblation:DuplicateCheckpoint','Duplicate function/run/algorithm identities.');
end
raw = sortrows(raw, {'Function','Run','AlgorithmIndex'});
raw.Usable = raw.Status ~= "error" & isfinite(raw.BestFitness);
writetable(raw, fullfile(result_dir,'raw_results.csv'), 'Encoding','UTF-8');
issues = raw(~raw.Usable | raw.BudgetReached | raw.NonfiniteInputCalls > 0 | ...
    raw.OutOfBoundsCalls > 0 | raw.NonfiniteFitnessCalls > 0, :);
writetable(issues,fullfile(result_dir,'issues.csv'),'Encoding','UTF-8');

rows = cell(numel(cfg.Functions)*numel(variants),1); rowIndex = 0;
for f = cfg.Functions
    for a = 1:numel(variants)
        rowIndex = rowIndex + 1;
        subset = raw(raw.Function == f & raw.AlgorithmIndex == a,:);
        valid = subset(subset.Usable,:);
        s = struct('Function',f,'AlgorithmIndex',a,'Algorithm',string(variants(a).name), ...
            'RecordedRuns',height(subset),'UsableRuns',height(valid),'PlannedRuns',cfg.Runs, ...
            'MeanFitness',NaN,'StdFitness',NaN,'MedianFitness',NaN,'MinFitness',NaN, ...
            'MeanError',NaN,'StdError',NaN,'MeanSeconds',NaN,'StdSeconds',NaN, ...
            'MeanEvaluations',NaN,'MinCompletedIterations',NaN,'MaxCompletedIterations',NaN, ...
            'BudgetHits',sum(subset.BudgetReached),'RunsWithInvalidCandidates', ...
            sum(subset.NonfiniteInputCalls > 0 | subset.OutOfBoundsCalls > 0), ...
            'NonfiniteInputCalls',sum(subset.NonfiniteInputCalls), ...
            'OutOfBoundsCalls',sum(subset.OutOfBoundsCalls),'RankByMeanFitness',NaN);
        if ~isempty(valid)
            s.MeanFitness = mean(valid.BestFitness); s.StdFitness = std(valid.BestFitness,0);
            s.MedianFitness = median(valid.BestFitness); s.MinFitness = min(valid.BestFitness);
            s.MeanError = mean(valid.ErrorFromOptimum); s.StdError = std(valid.ErrorFromOptimum,0);
            s.MeanSeconds = mean(valid.ElapsedSeconds); s.StdSeconds = std(valid.ElapsedSeconds,0);
            s.MeanEvaluations = mean(valid.Evaluations);
            s.MinCompletedIterations = min(valid.CompletedIterations);
            s.MaxCompletedIterations = max(valid.CompletedIterations);
        end
        rows{rowIndex} = s;
    end
end
byFunction = struct2table(vertcat(rows{:}));
completeFunctions = [];
for f = cfg.Functions
    select = byFunction.Function == f;
    if all(byFunction.UsableRuns(select) == cfg.Runs)
        byFunction.RankByMeanFitness(select) = tiedrank(byFunction.MeanFitness(select));
        completeFunctions(end+1) = f; %#ok<AGROW>
    end
end
writetable(byFunction,fullfile(result_dir,'summary_by_function.csv'),'Encoding','UTF-8');
rankRows = cell(numel(variants),1);
for a = 1:numel(variants)
    select = byFunction.AlgorithmIndex == a & ismember(byFunction.Function,completeFunctions);
    rankRows{a} = struct('AlgorithmIndex',a,'Algorithm',string(variants(a).name), ...
        'CompleteFunctions',numel(completeFunctions), ...
        'AverageRank',mean(byFunction.RankByMeanFitness(select)), ...
        'MeanSeconds',mean(byFunction.MeanSeconds(select)), ...
        'MeanEvaluations',mean(byFunction.MeanEvaluations(select)), ...
        'BudgetHits',sum(byFunction.BudgetHits(byFunction.AlgorithmIndex == a)), ...
        'RunsWithInvalidCandidates',sum(byFunction.RunsWithInvalidCandidates(byFunction.AlgorithmIndex == a))); %#ok<AGROW>
end
ranks = struct2table(vertcat(rankRows{:}));
ranks = sortrows(ranks,{'AverageRank','AlgorithmIndex'});
writetable(ranks,fullfile(result_dir,'average_ranks.csv'),'Encoding','UTF-8');

% Pairwise tests use the same function/run identities; missing runs stay missing.
contrasts = [4 5; 4 6; 4 7; 5 8; 4 9; 5 10; 4 11; 4 12; 3 1; 4 2; 4 1];
comparisonRows = cell(numel(cfg.Functions)*size(contrasts,1),1); index = 0;
for f = cfg.Functions
    for c = 1:size(contrasts,1)
        a = contrasts(c,1); b = contrasts(c,2);
        one = raw(raw.Function == f & raw.AlgorithmIndex == a & raw.Usable,:);
        two = raw(raw.Function == f & raw.AlgorithmIndex == b & raw.Usable,:);
        [~,ia,ib] = intersect(one.Run,two.Run);
        difference = one.BestFitness(ia)-two.BestFitness(ib);
        p = NaN; testStatus = "no_pairs";
        if ~isempty(difference)
            if all(difference == 0)
                p = 1; testStatus = "all_ties";
            else
                try
                    p = signrank(one.BestFitness(ia),two.BestFitness(ib));
                    testStatus = "ok";
                catch err
                    testStatus = string(err.identifier);
                end
            end
        end
        index = index + 1;
        comparisonRows{index} = struct('Function',f,'AlgorithmA',string(variants(a).name), ...
            'AlgorithmB',string(variants(b).name),'PairedRuns',numel(difference), ...
            'MeanDifference_A_minus_B',mean(difference),'A_Wins',sum(difference < 0), ...
            'Ties',sum(difference == 0),'A_Losses',sum(difference > 0), ...
            'PValue',p,'PValue_Holm',NaN,'TestStatus',testStatus); %#ok<AGROW>
    end
end
comparisons = struct2table(vertcat(comparisonRows{:}));
finiteP = find(isfinite(comparisons.PValue));
if ~isempty(finiteP)
    [ordered,order] = sort(comparisons.PValue(finiteP));
    corrected = min(1,cummax(ordered.*(numel(ordered):-1:1)'));
    comparisons.PValue_Holm(finiteP(order)) = corrected;
end
writetable(comparisons,fullfile(result_dir,'paired_contrasts.csv'),'Encoding','UTF-8');
result = struct('Completed',height(raw),'Planned',planned,'Failed',sum(~raw.Usable), ...
    'CompleteFunctions',numel(completeFunctions),'BudgetHits',sum(raw.BudgetReached), ...
    'RunsWithInvalidCandidates',sum(raw.NonfiniteInputCalls > 0 | raw.OutOfBoundsCalls > 0));
save(fullfile(result_dir,'summary.mat'),'result','raw','byFunction','ranks','comparisons','cfg');
fid = fopen(fullfile(result_dir,'summary.json'),'w','n','UTF-8');
fprintf(fid,'%s',jsonencode(result)); fclose(fid);
draw_plots(result_dir,cfg,variants,records,ranks);
end

function value = diag_value(record, role, field)
value = NaN;
if isfield(record.Diagnostics,role) && isfield(record.Diagnostics.(role),field)
    value = record.Diagnostics.(role).(field);
end
end

function validate_record(r,cfg,variants)
if ~(ismember(r.Function,cfg.Functions) && r.Run >= 1 && r.Run <= cfg.Runs && ...
        r.AlgorithmIndex >= 1 && r.AlgorithmIndex <= numel(variants) && ...
        strcmp(r.Algorithm,variants(r.AlgorithmIndex).name) && ...
        r.Seed == cfg.BaseSeed + 1000*r.Function + r.Run && ...
        r.Dimension == cfg.Dimension && r.Population == cfg.Population && ...
        r.MaxIterations == cfg.MaxIterations && r.MaxEvaluations == cfg.MaxEvaluations && ...
        r.Evaluations >= 0 && r.Evaluations <= cfg.MaxEvaluations && ...
        r.Evaluations == fix(r.Evaluations) && r.CompletedIterations >= 0 && ...
        r.CompletedIterations <= cfg.MaxIterations && ...
        ismember(r.Status,{'ok','budget_exhausted','error'}))
    error('PairNetAblation:InvalidCheckpoint','Checkpoint configuration or identity mismatch.');
end
if ~strcmp(r.Status,'error')
    if ~(isfinite(r.BestFitness) && numel(r.BestPosition) == cfg.Dimension && ...
            all(isfinite(r.BestPosition)) && all(r.BestPosition >= cfg.LowerBound & r.BestPosition <= cfg.UpperBound))
        error('PairNetAblation:InvalidCheckpoint','Usable checkpoint has no finite in-bounds best position.');
    end
end
end

function draw_plots(result_dir,cfg,variants,records,ranks)
folder = fullfile(result_dir,'figures');
if ~isfolder(folder), mkdir(folder); end
if any(isfinite(ranks.AverageRank))
    fig = figure('Visible','off','Color','w','Position',[100 100 1250 650]);
    cleanup = onCleanup(@() close_if_valid(fig)); %#ok<NASGU>
    barh(ranks.AverageRank);
    set(gca,'YTick',1:height(ranks),'YTickLabel',ranks.Algorithm,'YDir','reverse', ...
        'TickLabelInterpreter','none','FontSize',10);
    xlabel('Average rank by mean best valid fitness (lower is better)');
    title(sprintf('CEC2017 D%d | %s | runs=%d | %d complete functions', ...
        cfg.Dimension,cfg.Mode,cfg.Runs,max(ranks.CompleteFunctions)),'Interpreter','none');
    grid on;
    exportgraphics(fig,fullfile(folder,'average_ranks.png'),'Resolution',180);
    close(fig);
end
panels = {[1 2 3 4 5 6 7],[4 5 8 9 10 11 12]};
for f = cfg.Functions
    available = cellfun(@(r) r.Function == f && ~strcmp(r.Status,'error'), records);
    if ~any(available), continue; end
    fig = figure('Visible','off','Color','w','Position',[100 100 1450 650]);
    cleanup = onCleanup(@() close_if_valid(fig)); %#ok<NASGU>
    tiledlayout(1,2,'TileSpacing','compact','Padding','compact');
    for panel = 1:2
        nexttile; hold on;
        colors = lines(7);
        ids = panels{panel};
        for j = 1:numel(ids)
            a = ids(j);
            select = cellfun(@(r) r.Function == f && r.AlgorithmIndex == a && ~strcmp(r.Status,'error'),records);
            chosen = records(select);
            if isempty(chosen), continue; end
            limit = min(cellfun(@(r) r.CompletedIterations,chosen));
            if limit < 1, continue; end
            curves = cellfun(@(r) r.IterationBestSeen(1:limit), chosen,'UniformOutput',false);
            values = mean(vertcat(curves{:}),1)-100*f;
            color = colors(j,:); width = 1.3;
            if a == 4, color = [0 0 0]; width = 2.2; end
            semilogy(1:limit,max(values,1e-12),'LineWidth',width,'Color',color, ...
                'DisplayName',sprintf('%s (n=%d)',variants(a).name,numel(chosen)));
        end
        set(gca,'YScale','log','FontSize',10); grid on; box on;
        xlabel('Iteration (initialization is iteration 1)');
        ylabel('Mean best valid error, floor 10^{-12}');
        title(sprintf('F%d | D%d | panel %d',f,cfg.Dimension,panel));
        legend('Location','southoutside','Interpreter','none','FontSize',8,'NumColumns',2);
    end
    sgtitle({sprintf('CEC2017 D%d | %s | runs=%d | max iterations=%d', ...
        cfg.Dimension,cfg.Mode,cfg.Runs,cfg.MaxIterations), ...
        'Curves end at the last iteration completed by every included run'},'Interpreter','none');
    exportgraphics(fig,fullfile(folder,sprintf('convergence_F%02d.png',f)),'Resolution',160);
    close(fig);
end
end

function close_if_valid(fig)
if isgraphics(fig), close(fig); end
end
