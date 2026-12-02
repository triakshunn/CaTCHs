function make_specs(n, seed, outfile)
% Trial list for Liu's 300-trial speed-tracking experiment (paper, Results). The generator was never released;
% the protocol is the one described in the paper's published version (Section V):
%   - desired speed v1 for decisions 1-4, then a different value v2 from decision 5 on; v1, v2 ~ U[0.2, 2] m/s;
%   - start on the library gait whose speed is closest to v1.
% Choices the paper leaves open (made here):
%   - draws are uniform and independent (v2 ~= v1 with probability 1);
%   - "library gait" = a gait of Bez_fit_res_all.mat inside the paper's P = [0.25, 2] x [0.15, 0.7] and the gait
%     domain of Liu's MPC (the polygon and box of online_opt_*.m);
%   - its "speed" is p1 (the library's average-speed parameter): the start gait has the grid p1 nearest v1, and among
%     those the step length p2 whose speed under the MPC's own model (para.speed, online_para.mat) is closest to v1.
%     (Ranking by the model speed alone picks gaits that barely walk, e.g. (1.62, 0.70) for v1 = 0.45.)
% Writes trial, v1, v2, p1_0, p2_0 to outfile. Run setup_mac first.
if nargin < 1, n = 300; end
if nargin < 2, seed = 563; end
if nargin < 3, outfile = fullfile(fileparts(mfilename('fullpath')), 'specs_random300.csv'); end
[P, s] = library_speeds();
rng(seed, 'twister');
v = 0.2 + 1.8 * rand(n, 2);
i = zeros(n, 1);
for t = 1:n
    d = abs(P(:, 1) - v(t, 1)); c = find(d <= min(d) + 1e-9);
    [~, j] = min(abs(s(c) - v(t, 1))); i(t) = c(j);
end
T = table((1:n).', v(:, 1), v(:, 2), P(i, 1), P(i, 2), 'VariableNames', {'trial', 'v1', 'v2', 'p1_0', 'p2_0'});
writetable(T, outfile);
fprintf('%d trials (seed %d) -> %s\n', n, seed, outfile);
end

function [P, s] = library_speeds()
% Library gaits inside the MPC domain and their speed under the MPC's speed model.
S = load('online_para.mat'); B = load('my_bnd.mat');
L = load('Bez_fit_res_all.mat');
P = unique(L.P_map(:, 1:2), 'rows');
ps = (P - B.p_mid) * 2 ./ B.p_scale;                       % Liu's scaling of P
pt = [-0.8775 -0.7039; 0.8881 0.7498; -0.8775 -0.6538; -0.1223 0.7498; -0.7346 -0.7039; 0.8881 0.2986];
in = ps(:, 2) <= (pt(4,2)-pt(3,2))/(pt(4,1)-pt(3,1))*(ps(:, 1)-pt(3,1)) + pt(3,2) & ...  % his c(1), c(2)
     ps(:, 2) >= (pt(6,2)-pt(5,2))/(pt(6,1)-pt(5,1))*(ps(:, 1)-pt(5,1)) + pt(5,2) & ...
     all(ps >= pt(1, :) & ps <= pt(2, :), 2) & ...                                    % his LB, UB
     P(:, 1) >= 0.25 & P(:, 1) <= 2 & P(:, 2) >= 0.15 & P(:, 2) <= 0.7;                % the paper's P
P = P(in, :); ps = ps(in, :);
f = S.para.speed.f;
s = zeros(size(P, 1), 1);
for k = 1:numel(s)
    s(k) = f.M * prod(ps(k, :) .^ f.p, 2);
end
end
