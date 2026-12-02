function write_mpc_reference(npts)
% MATLAB reference values for the Python MPC (mpc/liu_mpc.py): Liu's own cost and constraint functions, evaluated at
% random points, written to reference/matlab/mpc_values.csv for tests/check_mpc_vs_matlab.py.
% Liu's speedtrack / nlconstr / nlconstr_pd are local functions of Step6.MPC/online_opt_speedtracker.m and
% online_opt_naive.m, so they can't be called from outside. This script copies their text, verbatim, into a temporary
% file at run time (his repo is not touched, and no copy is kept). Run from CaTCHs/:  matlab -batch "addpath tests; write_mpc_reference"
if nargin < 1, npts = 300; end
here = fileparts(fileparts(mfilename('fullpath')));
mpc = fullfile(here, 'third_party', 'TA_GaitDesign', 'Step6.MPC');
tmp = tempname; mkdir(tmp); cleanup = onCleanup(@() cleanup_tmp(tmp));
write_wrapper(tmp, 'liu_eval_proposed', fullfile(mpc, 'online_opt_speedtracker.m'), 'speedtrack', 'nlconstr', true);
write_wrapper(tmp, 'liu_eval_naive', fullfile(mpc, 'online_opt_naive.m'), 'speedtrack', 'nlconstr_pd', false);
addpath(tmp);
S = load(fullfile(mpc, 'online_para.mat')); para = S.para;
LB = [-0.8775 -0.7039]; UB = [0.8881 0.7498];
rng(0);
y1s = -0.6 + 1.2 * rand(npts, 1);                          % scaled y1, around Liu's y1 >= 0 range
d = 0.2 + 1.8 * rand(npts, 3);                             % desired speeds
prep2 = LB(2) + (UB(2) - LB(2)) * rand(npts, 1);           % scaled p2(i-1)
p = repmat(LB, npts, 3) + repmat(UB - LB, npts, 3) .* rand(npts, 6);
R = zeros(npts, 11 + 1 + 6 + 15 + 90 + 7 + 42);
for i = 1:npts
    [f, g, c, dc] = liu_eval_proposed(p(i,:), d(i,:), para, y1s(i), [0, prep2(i)]);
    [~, ~, cn, dcn] = liu_eval_naive(p(i,:), d(i,:), para, y1s(i), []);
    R(i,:) = [y1s(i), prep2(i), d(i,:), p(i,:), f, g(:)', c(:)', reshape(dc', 1, []), cn(:)', reshape(dcn', 1, [])];
end
hdr = [{'y1s', 'prep2s', 'd1', 'd2', 'd3'}, arrayfun(@(k) sprintf('p%d', k), 1:6, 'UniformOutput', false), {'f'}, ...
       arrayfun(@(k) sprintf('g%d', k), 1:6, 'UniformOutput', false), arrayfun(@(k) sprintf('c%d', k), 1:15, 'UniformOutput', false), ...
       reshape(arrayfun(@(k, j) sprintf('dc%d_%d', k, j), repmat((1:15)', 1, 6), repmat(1:6, 15, 1), 'UniformOutput', false)', 1, []), ...
       arrayfun(@(k) sprintf('cn%d', k), 1:7, 'UniformOutput', false), ...
       reshape(arrayfun(@(k, j) sprintf('dcn%d_%d', k, j), repmat((1:7)', 1, 6), repmat(1:6, 7, 1), 'UniformOutput', false)', 1, [])];
out = fullfile(here, 'reference', 'matlab', 'mpc_values.csv');
fid = fopen(out, 'w'); fprintf(fid, '%s\n', strjoin(hdr, ',')); fclose(fid);
writematrix(R, out, 'WriteMode', 'append');
fprintf('wrote %d points to %s\n', npts, out);
end

function write_wrapper(dir, name, src, fcost, fcon, proposed)
% name.m = a wrapper that calls Liu's local cost and constraint functions, followed by their text copied from src.
txt = fileread(src);
k = regexp(txt, ['\nfunction \[f,g\] = ' fcost '\('], 'once');           % his local functions start here, to the end
if proposed, call = [fcon '(p, y1s, para, prep)']; else, call = [fcon '(p, y1s, para)']; end
head = sprintf(['function [f, g, c, dc] = %s(p, d, para, y1s, prep)\n' ...
                '[f, g] = %s(p, d, para, 100);\n[c, ~, dc, ~] = %s;\ndc = dc'';\nend\n'], name, fcost, call);
fid = fopen(fullfile(dir, [name '.m']), 'w'); fwrite(fid, [head txt(k:end)]); fclose(fid);
end

function cleanup_tmp(tmp)
rmpath(tmp); rmdir(tmp, 's');
end
