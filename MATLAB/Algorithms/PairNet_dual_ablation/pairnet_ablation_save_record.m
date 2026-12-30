function pairnet_ablation_save_record(pathname, record)
% Publish a complete MAT file atomically. A killed worker leaves no final file.
folder = fileparts(pathname);
temporary = [tempname(folder), '.partial.mat'];
save(temporary, 'record', '-v7');
[ok, message] = movefile(temporary, pathname, 'f');
if ~ok, error('PairNetAblation:SaveFailed', '%s', message); end
end
