clc; clear; close all;
global initial_flag

% 与原main.m一样，主要实验参数集中在这里。
dimension = 50;
lowerbound = -100;
upperbound = 100;
Max_iterations = 500;     % 初始化计为第1轮
pop = 30;
runs = 30;                % 每个函数、每种算法独立运行30次
max_evaluations = 50000;
func_list = [1,3:30];
% 新批次随机生成并记录种子；续跑自动读取原批次种子。
requested_workers = 12;    % 最多同时运行的算法数，受本地进程数上限约束
resume_directory = '';    % 续跑时填写已有结果目录；为空则新建结果目录

project_root = fileparts(mfilename('fullpath'));
algorithm_dir = fullfile(project_root,'Algorithms','PairNet_dual_ablation');
addpath(project_root,algorithm_dir);
cd(project_root);
validateattributes(dimension,{'numeric'},{'scalar','real','finite','integer','>=',1});
validateattributes(pop,{'numeric'},{'scalar','integer','>=',2});
validateattributes(Max_iterations,{'numeric'},{'scalar','integer','>=',1});
validateattributes(runs,{'numeric'},{'scalar','integer','>=',1});
validateattributes(max_evaluations,{'numeric'},{'scalar','integer','>=',1});
validateattributes(requested_workers,{'numeric'},{'scalar','integer','>=',1});
validateattributes(lowerbound,{'numeric'},{'scalar','real','finite'});
validateattributes(upperbound,{'numeric'},{'scalar','real','finite','>',lowerbound});
assert(isvector(func_list) && ~isempty(func_list) && all(ismember(func_list,[1,3:30])) ...
    && numel(unique(func_list)) == numel(func_list),'函数列表应为F1、F3～F30的非重复编号。');
func_list = reshape(func_list,1,[]);
% 在启动并行池前检查实际维度的数据，避免CEC MEX读取不存在的文件。
for f = func_list
    required_inputs = {sprintf('M_%d_D%d.txt',f,dimension),sprintf('shift_data_%d.txt',f)};
    if (f >= 11 && f <= 20) || f == 29 || f == 30
        required_inputs{end+1} = sprintf('shuffle_data_%d_D%d.txt',f,dimension);
    end
    for k = 1:numel(required_inputs)
        file = fullfile(project_root,'input_data',required_inputs{k});
        if ~isfile(file)
            error('PairNetAblation:MissingInput','缺少%d维 F%d 所需CEC数据：%s',dimension,f,file);
        end
    end
end
% 保留同函数、同轮次各算法的配对种子，并保证实际种子不超出uint32范围。
max_base_seed = double(intmax('uint32')) - 1000*max(func_list) - runs;
assert(max_base_seed >= 0,'运行次数过大，实际种子将超出uint32范围。');
if isempty(resume_directory)
    rng('shuffle');
    base_seed = randi([0,max_base_seed]);
else
    seed_config = load(fullfile(resume_directory,'configuration.mat'),'cfg');
    base_seed = seed_config.cfg.BaseSeed;
end
validateattributes(base_seed,{'numeric'},{'scalar','real','finite','integer', ...
    '>=',0,'<=',max_base_seed});
variants = pairnet_ablation_variants();
AlgoNames = {variants.name};
nAlgo = numel(variants);
cfg = pairnet_ablation_config('formal');
cfg.Dimension = dimension; cfg.Population = pop; cfg.MaxIterations = Max_iterations;
cfg.MaxEvaluations = max_evaluations; cfg.Runs = runs; cfg.Functions = func_list;
cfg.LowerBound = lowerbound; cfg.UpperBound = upperbound; cfg.BaseSeed = base_seed;
cfg.Mode = 'formal';
source_state = pairnet_ablation_source_state(algorithm_dir);
% 共享校验器保留原样，兼容旧30维结果；其他维度在此替换对应数据指纹。
if dimension ~= 30
    source_state(endsWith({source_state.path},'D30.txt')) = [];
    dimension_inputs = dir(fullfile(project_root,'input_data',sprintf('*D%d.txt',dimension)));
    for k = 1:numel(dimension_inputs)
        file = fullfile(dimension_inputs(k).folder,dimension_inputs(k).name);
        fid = fopen(file,'rb');
        if fid < 0, error('PairNetAblation:MissingSource','Cannot open %s.',file); end
        bytes = fread(fid,Inf,'*uint8'); fclose(fid);
        digest = java.security.MessageDigest.getInstance('SHA-256');
        digest.update(typecast(bytes,'int8'));
        hash = lower(reshape(dec2hex(typecast(digest.digest(),'uint8'),2)',1,[]));
        source_state(end+1,1) = struct('path',file,'sha256',hash); %#ok<SAGROW>
    end
    [~,order] = sort({source_state.path});
    source_state = source_state(order);
end
expected = numel(func_list)*runs*nAlgo;
resultDir = '';
pool_cleanup = [];
try

% 每个函数内：第1轮12算法全部完成后才进入第2轮；30轮完成再换函数。
[actual_workers,pool_cleanup] = main_ablation_pool(requested_workers);
cfg.Workers = actual_workers;
if isempty(resume_directory)
    output_parent = fullfile(project_root,'ablation_results');
    if ~isfolder(output_parent), mkdir(output_parent); end
    [~,suffix] = fileparts(tempname(output_parent));
    resultDir = fullfile(output_parent,['D',num2str(dimension),'_main_',datestr(now,'yyyymmdd_HHMMSS'),'_',suffix]);
    mkdir(resultDir); mkdir(fullfile(resultDir,'runs'));
    save(fullfile(resultDir,'configuration.mat'),'cfg','variants','source_state');
    main_ablation_json(fullfile(resultDir,'configuration.json'), ...
        struct('configuration',cfg,'variants',variants,'sources',source_state));
else
    resultDir = resume_directory;
    saved = load(fullfile(resultDir,'configuration.mat'));
    assert(isequal(saved.source_state,source_state) && isequal(saved.variants,variants), ...
        '源码或CEC数据已变化，不能混入同一次实验。');
    keys = {'Dimension','Population','MaxIterations','MaxEvaluations','Runs', ...
        'Functions','LowerBound','UpperBound','BaseSeed'};
    for k = 1:numel(keys)
        assert(isequal(cfg.(keys{k}),saved.cfg.(keys{k})), ...
            '续跑参数与原实验不一致：%s',keys{k});
    end
    if isfile(fullfile(resultDir,'STOP_REQUESTED'))
        delete(fullfile(resultDir,'STOP_REQUESTED'));
    end
end
snapshot = fullfile(resultDir,'main_ablation_D50.source.txt');
if ~isfile(snapshot), copyfile([mfilename('fullpath'),'.m'],snapshot); end
Results = struct();
processed_functions = [];
stop_requested = false;
fprintf('%d维消融：%d个函数 × %d种算法 × %d次 = %d次优化；并行数=%d。\n', ...
    dimension,numel(func_list),nAlgo,runs,expected,actual_workers);
fprintf('本批基准种子：%.0f（已保存；逐次实际种子见Seed记录）。\n',base_seed);
fprintf('结果目录：%s\n',resultDir);

    for f_idx = 1:numel(func_list)
        func_num = func_list(f_idx);
        fprintf('\n========== 正在处理函数 F%d（%d/%d） ==========\n', ...
            func_num,f_idx,numel(func_list));
        data = main_ablation_empty(runs,nAlgo);
        for run_index = 1:runs
            if isfile(fullfile(resultDir,'STOP_REQUESTED')), stop_requested = true; break; end
            initial_flag = 0;
            fprintf('  F%d：第 %d / %d 轮，固定同一函数运行全部%d种算法。\n', ...
                func_num,run_index,runs,nAlgo);
            % 轮换提交顺序；同一轮仍是相同函数、相同种子的12种算法。
            order = circshift(1:nAlgo,[0,mod(run_index-1,nAlgo)]);
            row_records = cell(1,nAlgo);
            missing_slots = [];
            for slot = 1:nAlgo
                a = order(slot);
                file = main_ablation_record_path(resultDir,func_num,run_index,a);
                if isfile(file)
                    loaded = load(file,'record');
                    main_ablation_check(loaded.record,cfg,variants(a),func_num,run_index,a);
                    row_records{slot} = loaded.record;
                else
                    missing_slots(end+1) = slot; %#ok<SAGROW>
                end
            end
            new_records = cell(1,numel(missing_slots));
            if actual_workers > 1
                parfor (pending = 1:numel(missing_slots),actual_workers)
                    slot = missing_slots(pending);
                    a = order(slot);
                    new_records{pending} = main_ablation_execute(cfg,variants(a),func_num, ...
                        run_index,a,resultDir,project_root,algorithm_dir);
                end
            else
                for pending = 1:numel(missing_slots)
                    slot = missing_slots(pending);
                    a = order(slot);
                    new_records{pending} = main_ablation_execute(cfg,variants(a),func_num, ...
                        run_index,a,resultDir,project_root,algorithm_dir);
                end
            end
            for pending = 1:numel(missing_slots)
                row_records{missing_slots(pending)} = new_records{pending};
            end
            for slot = 1:nAlgo
                r = row_records{slot};
                if isempty(r), continue; end
                a = order(slot);
                data.FinalBest(run_index,a) = r.BestFitness;
                data.AlgorithmReturnedFitness(run_index,a) = r.AlgorithmReturnedFitness;
                data.ElapsedSeconds(run_index,a) = r.ElapsedSeconds;
                data.EvaluationCounts(run_index,a) = r.Evaluations;
                data.CompletedIterations(run_index,a) = r.CompletedIterations;
                data.Seeds(run_index,a) = r.Seed;
                data.Status(run_index,a) = string(r.Status);
                data.BudgetStopped(run_index,a) = r.BudgetReached;
                data.NonfiniteInputCalls(run_index,a) = r.NonfiniteInputCalls;
                data.OutOfBoundsCalls(run_index,a) = r.OutOfBoundsCalls;
            end
            % 按固定算法顺序打印，避免并行消息交错。
            for a = 1:nAlgo
                fprintf('    %-25s 分数=%-14.7g 评价=%-6g 耗时=%.3fs 状态=%s\n', ...
                    AlgoNames{a},data.FinalBest(run_index,a),data.EvaluationCounts(run_index,a), ...
                    data.ElapsedSeconds(run_index,a),data.Status(run_index,a));
            end
            main_ablation_progress(resultDir,expected,'running',func_num,run_index);
            if isfile(fullfile(resultDir,'STOP_REQUESTED')), stop_requested = true; break; end
        end
        % 与原main.m相同：一个函数结束就立即导出原始结果、Excel和箱线图。
        Results(func_num).Table = main_ablation_export_function(resultDir,cfg,func_num,AlgoNames,data);
        processed_functions(end+1) = func_num; %#ok<SAGROW>
        main_ablation_export_total(resultDir,Results,processed_functions,AlgoNames);
        if stop_requested, break; end
    end
    summary = summarize_PairNet_dual_ablation(resultDir);
    totals = load(fullfile(resultDir,'summary.mat'));
    if isfield(totals,'ranks')
        writetable(totals.ranks,fullfile(resultDir,'Average_Ranks.xlsx'), ...
            'WriteMode','overwritesheet','UseExcel',false);
    end
    if summary.Completed < expected, state = 'paused';
    elseif summary.Failed > 0, state = 'complete_with_errors';
    else, state = 'complete'; end
    main_ablation_progress(resultDir,expected,state,func_num,run_index);
    fprintf('\n========== %s：已记录%d/%d次，失败%d次 ==========\n', ...
        state,summary.Completed,expected,summary.Failed);
    fprintf('结果目录：%s\n',resultDir);
catch err
    if ~isempty(resultDir) && isfolder(resultDir)
        main_ablation_progress(resultDir,expected,'interrupted_or_error',NaN,NaN);
    end
    clear pool_cleanup
    rethrow(err);
end
clear pool_cleanup

function [workers,cleanup] = main_ablation_pool(requested)
cleanup = [];
workers = 1;
if requested <= 1 || ~license('test','Distrib_Computing_Toolbox'), return; end
pool = gcp('nocreate');
if isempty(pool)
    cluster = parcluster('Processes');
    workers = min(requested,cluster.NumWorkers);
    fprintf('请求并行数=%d，Processes上限=%d，实际使用=%d。\n',requested,cluster.NumWorkers,workers);
    pool = parpool(cluster,workers);
    cleanup = onCleanup(@() delete(pool));
elseif ~isa(pool,'parallel.ProcessPool')
    error('PairNetAblation:ThreadPool','CEC MEX需要Processes进程池，请先关闭现有线程池。');
else
    workers = min(requested,pool.NumWorkers);
end
end

function record = main_ablation_execute(cfg,variant,func_num,run_index,a,resultDir,project_root,algorithm_dir)
record = [];
if isfile(fullfile(resultDir,'STOP_REQUESTED')), return; end
old_folder = pwd;
old_threads = maxNumCompThreads(1);
cleanup = onCleanup(@() main_ablation_restore(old_folder,old_threads)); %#ok<NASGU>
addpath(project_root,algorithm_dir); cd(project_root);
record = pairnet_ablation_run_one(cfg,variant,func_num,run_index);
record.AlgorithmIndex = a; record.Workers = cfg.Workers; record.MathThreadsPerWorker = 1;
pairnet_ablation_save_record(main_ablation_record_path(resultDir,func_num,run_index,a),record);
end

function main_ablation_restore(folder,threads)
cd(folder); maxNumCompThreads(threads);
end

function file = main_ablation_record_path(resultDir,f,r,a)
file = fullfile(resultDir,'runs',sprintf('F%02d_R%02d_A%02d.mat',f,r,a));
end

function main_ablation_check(r,cfg,variant,f,run_index,a)
assert(r.Function == f && r.Run == run_index && r.AlgorithmIndex == a ...
    && strcmp(r.Algorithm,variant.name) && r.Seed == cfg.BaseSeed+1000*f+run_index ...
    && r.Dimension == cfg.Dimension && r.Population == cfg.Population ...
    && r.MaxIterations == cfg.MaxIterations && r.MaxEvaluations == cfg.MaxEvaluations ...
    && r.Evaluations >= 0 && r.Evaluations <= cfg.MaxEvaluations, ...
    '检查点身份或参数不一致，拒绝覆盖已有记录。');
end

function data = main_ablation_empty(runs,nAlgo)
fields = {'FinalBest','AlgorithmReturnedFitness','ElapsedSeconds','EvaluationCounts', ...
    'CompletedIterations','Seeds','NonfiniteInputCalls','OutOfBoundsCalls'};
for k = 1:numel(fields), data.(fields{k}) = nan(runs,nAlgo); end
data.Status = repmat("not_run",runs,nAlgo);
data.BudgetStopped = false(runs,nAlgo);
end

function stats = main_ablation_export_function(resultDir,cfg,f,AlgoNames,data)
nAlgo = numel(AlgoNames);
Mean = nan(nAlgo,1); Std = Mean; MeanTime_s = Mean; MeanEvaluations = Mean;
ValidRuns = zeros(nAlgo,1); FailedRuns = ValidRuns; RecordedRuns = ValidRuns;
BudgetStops = ValidRuns; RunsWithInvalidCandidates = ValidRuns;
for a = 1:nAlgo
    valid = isfinite(data.FinalBest(:,a)) & data.Status(:,a) ~= "error" & data.Status(:,a) ~= "not_run";
    ValidRuns(a) = sum(valid); FailedRuns(a) = sum(data.Status(:,a) == "error");
    RecordedRuns(a) = sum(data.Status(:,a) ~= "not_run");
    BudgetStops(a) = sum(data.BudgetStopped(:,a));
    RunsWithInvalidCandidates(a) = sum(data.NonfiniteInputCalls(:,a) > 0 | data.OutOfBoundsCalls(:,a) > 0);
    if any(valid)
        Mean(a) = mean(data.FinalBest(valid,a)); Std(a) = std(data.FinalBest(valid,a),0);
        MeanTime_s(a) = mean(data.ElapsedSeconds(valid,a));
        MeanEvaluations(a) = mean(data.EvaluationCounts(valid,a));
    end
end
Algorithm = string(AlgoNames(:));
stats = table(Algorithm,Mean,Std,RecordedRuns,ValidRuns,FailedRuns,BudgetStops, ...
    MeanTime_s,MeanEvaluations,RunsWithInvalidCandidates);
payload = data;
payload.AlgoNames = AlgoNames; payload.dimension = cfg.Dimension; payload.func_num = f;
payload.runs = cfg.Runs; payload.pop = cfg.Population; payload.Max_iterations = cfg.MaxIterations;
payload.lowerbound = cfg.LowerBound; payload.upperbound = cfg.UpperBound;
payload.max_evaluations = cfg.MaxEvaluations; payload.cfg = cfg;
save(fullfile(resultDir,sprintf('RawResults_D%d_F%d.mat',cfg.Dimension,f)),'-struct','payload');
writetable(stats,fullfile(resultDir,sprintf('Results_F%d.xlsx',f)), ...
    'WriteMode','overwritesheet','UseExcel',false);
if all(isfinite(data.FinalBest(:))) && all(data.Status(:) ~= "error")
    fig = figure('Visible','off','Color','w','Position',[100 100 1450 650]);
    cleanup = onCleanup(@() close_if_valid(fig)); %#ok<NASGU>
    if cfg.Runs == 1
        plot(1:numel(AlgoNames),data.FinalBest,'o');
        xticks(1:numel(AlgoNames)); xticklabels(AlgoNames);
    else
        boxplot(data.FinalBest,'Labels',AlgoNames,'Whisker',1.5,'Symbol','r+');
    end
    set(gca,'TickLabelInterpreter','none','FontSize',9); xtickangle(35);
    xlabel('Algorithm'); ylabel('Final best valid fitness');
    title(sprintf('CEC2017 F%d | D=%d | runs=%d | %s',f,cfg.Dimension,cfg.Runs,cfg.Mode),'Interpreter','none');
    grid on; box on;
    if all(data.FinalBest(:) > 0), set(gca,'YScale','log'); end
    exportgraphics(fig,fullfile(resultDir,sprintf('Boxplot_D%d_F%d.png',cfg.Dimension,f)),'Resolution',180);
    close(fig);
else
    warning('PairNetAblation:IncompleteBoxplot','F%d存在失败或未完成记录；保存原始数据和统计，跳过箱线图。',f);
end
fprintf('  F%d已保存：原始MAT、Results_F%d.xlsx、箱线图（完整有效时）。\n',f,f);
end

function main_ablation_export_total(resultDir,Results,functions,AlgoNames)
values = nan(numel(functions),2*numel(AlgoNames));
labels = cell(1,2*numel(AlgoNames));
for a = 1:numel(AlgoNames)
    labels{2*a-1} = [AlgoNames{a},'_Mean']; labels{2*a} = [AlgoNames{a},'_Std'];
end
for k = 1:numel(functions)
    stats = Results(functions(k)).Table;
    for a = 1:numel(AlgoNames), values(k,2*a-1) = stats.Mean(a); values(k,2*a) = stats.Std(a); end
end
table_values = array2table(values,'VariableNames',labels);
table_values = [table("F"+string(functions(:)),'VariableNames',{'Function'}),table_values];
writetable(table_values,fullfile(resultDir,'Summary_All_Functions.xlsx'), ...
    'WriteMode','overwritesheet','UseExcel',false);
end

function main_ablation_progress(resultDir,planned,state,f,r)
recorded = numel(dir(fullfile(resultDir,'runs','F*_R*_A*.mat')));
main_ablation_json(fullfile(resultDir,'progress.json'),struct('state',state,'recorded',recorded, ...
    'planned',planned,'current_function',f,'current_run',r,'updated',datestr(now,31)));
end

function main_ablation_json(file,value)
fid = fopen(file,'w','n','UTF-8');
if fid < 0, error('PairNetAblation:WriteFailed','无法写入：%s',file); end
cleanup = onCleanup(@() fclose(fid)); %#ok<NASGU>
fprintf(fid,'%s',jsonencode(value));
end

function close_if_valid(fig)
if isgraphics(fig), close(fig); end
end
