function T = replay_liu_data(idx, outfile)
% Replay Liu's recorded steps (Step3.Dynamics_Bounds/Sim_results.mat, the data his bounds B1-B4 were fitted to)
% through his released simulator: start at the recorded mid-stance state y_minus, apply the recorded gait k_plus,
% and compare y1(i+1) (dth_plus), y2 (phi), y3, y4 and the error code with what he recorded.
% idx: record indices (default: all usable records). Writes a CSV if outfile is given.
setup_liu;
S = load('Sim_results.mat'); r = S.result;
if nargin < 1 || isempty(idx), idx = 1:numel(r); end
n = numel(idx); T = nan(n, 14);
for j = 1:n
    i = idx(j); z = r(i);
    T(j, 1:6) = [i, z.err, z.k_plus(:)', z.dth_minus, nan];
    if numel(z.y_minus) ~= 14, continue; end
    liu = [val(z.dth_plus), val(z.phi), val(z.y3), val(z.y4)];
    try
        [~, ~, info, err] = Sim_RABBIT_walking(z.y_minus(1:7), z.y_minus(8:14), z.k_plus(1), z.k_plus(2), 0);
        o = step_outputs(info);
        if err ~= 0 && err ~= 2 && err ~= 1, o.y1 = nan; end
    catch
        err = -9; o = struct('y1', nan, 'y2', nan, 'y3', nan, 'y4', nan);
    end
    T(j, 6:14) = [err, liu, o.y1, o.y2, o.y3, o.y4];
end
if nargin >= 2
    hdr = 'rec,err_liu,p1,p2,y1,err_ours,y1n_liu,y2_liu,y3_liu,y4_liu,y1n_ours,y2_ours,y3_ours,y4_ours';
    fid = fopen(outfile, 'w'); fprintf(fid, '%s\n', hdr); fclose(fid);
    writematrix(T, outfile, 'WriteMode', 'append');
end
end

function v = val(x)
if isempty(x), v = nan; else, v = x(1); end
end
