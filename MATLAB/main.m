clc; clear; close all;
global initial_flag

% ---------- 固定参数 ----------
dimension = 30;  % 30, 50 or 100
lowerbound = -100;
upperbound = 100;
Max_iterations = 500;
pop = 30;
runs =30;   % 每次函数独立运行次数

% ---------- 算法配置 ----------
AlgoNames = {'ESC','WOA','BOA','HHO','AEO','AVOA','COOT','ECOOT','PairNet_dual','GLO'};
nAlgo = length(AlgoNames);

% 要测试的函数编号（CEC2017 从1到30，跳过2）
func_list = [1, 3:30];   % 排除F2

% ---------- 结果存储 ----------
Results = struct();
project_root = fileparts(mfilename('fullpath'));
cd(project_root);
addpath(genpath(fullfile(project_root,'Algorithms')));
assert(ismember(dimension,[30,50,100]) && isscalar(dimension),'Choose 30, 50 or 100 dimensions.');
assert(~isempty(func_list) && all(ismember(func_list,[1,3:30])),'Invalid CEC function list.');
output_parent = fullfile(project_root,'results');
if ~isfolder(output_parent), mkdir(output_parent); end
[~,suffix] = fileparts(tempname(output_parent));
output_dir = fullfile(output_parent,sprintf('D%d_%s',dimension,suffix));
mkdir(output_dir);

% ---------- 外层循环：遍历函数 ----------
for f_idx = 1:length(func_list)
    func_num = func_list(f_idx);
    fprintf('\n========== 正在处理函数 F%d ==========\n', func_num);


    fhd = str2func('cec17_func');
    fobj = @(x) feval(fhd, x(:), func_num);

    FinalBest = zeros(runs, nAlgo);

    for run = 1:runs
        fprintf('  Run %d / %d ...\n', run, runs);

        % 1. ESC
        [~, ~, conv] = ESC( pop, Max_iterations, lowerbound, upperbound, dimension, fobj);
        FinalBest(run, 1) = conv(end);

        % 2. WOA
        [~, ~, conv] = WOA(pop, Max_iterations, lowerbound, upperbound, dimension, fhd, func_num);
        FinalBest(run, 2) = conv(end);

        % 3. BOA
        [~, ~, conv] = BOA(pop, Max_iterations, lowerbound, upperbound, dimension, fhd, func_num);
        FinalBest(run, 3) = conv(end);

        % 4. HHO
        [~, ~, conv] = HHO(pop, Max_iterations, lowerbound, upperbound, dimension, fhd, func_num);
        FinalBest(run, 4) = conv(end);

        % 5. AEO
        [~, ~, conv] = AEO(pop, Max_iterations, lowerbound, upperbound, dimension, fhd, func_num);
        FinalBest(run, 5) = conv(end);

        % 6. AVOA
        [~, ~, conv] = AVOA(pop, Max_iterations, lowerbound, upperbound, dimension, fhd, func_num);
        FinalBest(run, 6) = conv(end);

        % 7. COOT
        [~, ~, conv] = COOT(pop, Max_iterations, lowerbound, upperbound, dimension, fhd, func_num);
        FinalBest(run, 7) = conv(end);

        % 8. ECOOT
        conv = ECOOT(pop, Max_iterations, lowerbound, upperbound, dimension, fhd, func_num);
        FinalBest(run, 8) = conv(end);


        % 9. PND-ECOOT
        conv = PairNet_dual(pop, Max_iterations, lowerbound, upperbound, dimension, fhd, func_num);
        FinalBest(run, 9) = conv(end);

        % 10. GLO
        [~, ~, conv] = GLO_CEC2017(pop, Max_iterations, ...
            lowerbound, upperbound, dimension, fhd, func_num);
        FinalBest(run, 10) = conv(end);
    end

    MeanVal = mean(FinalBest, 1);
    StdVal  = std(FinalBest, 0, 1);

    Results(func_num).Mean = MeanVal;
    Results(func_num).Std  = StdVal;
    Results(func_num).AlgoNames = AlgoNames;

    % ---------- 导出到 Excel（每个函数单独一个文件） ----------
    T = table(AlgoNames', MeanVal', StdVal', 'VariableNames', {'Algorithm','Mean','Std'});
    filename = fullfile(output_dir,sprintf('Results_F%d.xlsx', func_num));
    writetable(T, filename);
    fprintf('  已保存 F%d 结果到 %s\n', func_num, filename);
end

fprintf('\n========== 所有函数处理完毕 ==========\n');

% ========== 修正：汇总到一个Excel文件 ==========
summary_row_names = cell(length(func_list), 1);
summary_data = zeros(length(func_list), nAlgo * 2);
for f_idx = 1:length(func_list)
    func_num = func_list(f_idx);
    summary_row_names{f_idx} = sprintf('F%d', func_num);
    % 交替排列：Mean1, Std1, Mean2, Std2, ...
    row = [];
    for a = 1:nAlgo
        row = [row, Results(func_num).Mean(a), Results(func_num).Std(a)];
    end
    summary_data(f_idx, :) = row;
end

% 构建列名（交替 Mean/Std）
col_names = cell(1, nAlgo*2);
for a = 1:nAlgo
    col_names{2*a-1} = [AlgoNames{a} '_Mean'];
    col_names{2*a}   = [AlgoNames{a} '_Std'];
end

T_summary = array2table(summary_data, 'VariableNames', col_names);
T_summary = [table(summary_row_names, 'VariableNames', {'Function'}), T_summary];

summary_filename = fullfile(output_dir,'Summary_All_Functions.xlsx');
writetable(T_summary, summary_filename);
fprintf('汇总结果已保存到 %s\n', summary_filename);
