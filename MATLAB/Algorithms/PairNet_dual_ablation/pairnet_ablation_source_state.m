function state = pairnet_ablation_source_state(algorithm_dir)
root = fileparts(fileparts(algorithm_dir));
code = dir(fullfile(algorithm_dir, '*.m'));
inputs = [dir(fullfile(root, 'input_data', '*D30.txt')); ...
    dir(fullfile(root, 'input_data', 'shift_data_*.txt'))];
paths = {fullfile(root, ['cec17_func.',mexext])};
for k = 1:numel(code), paths{end+1,1} = fullfile(code(k).folder, code(k).name); end %#ok<AGROW>
for k = 1:numel(inputs), paths{end+1,1} = fullfile(inputs(k).folder, inputs(k).name); end %#ok<AGROW>
paths = {fullfile(root, ['cec17_func.',mexext])};
state = struct('path', paths, 'sha256', repmat({''}, numel(paths), 1));
for k = 1:numel(paths)
    fid = fopen(paths{k}, 'rb');
    if fid < 0, error('PairNetAblation:MissingSource', 'Cannot open %s.', paths{k}); end
    bytes = fread(fid, Inf, '*uint8'); fclose(fid);
    digest = java.security.MessageDigest.getInstance('SHA-256');
    digest.update(typecast(bytes, 'int8'));
    state(k).sha256 = lower(reshape(dec2hex(typecast(digest.digest(), 'uint8'), 2)', 1, []));
end
end
