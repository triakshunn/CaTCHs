function S = summarize_trials(tag, diagtag)
% Per-method summary of results/TAG_part*.csv (run_trials.m), in the terms of Liu's paper: fall rate over the
% trials and optimizer time per decision. A trial's outcome is the err of its last decision:
%   fell (3-8), step too long (1, his loops stop there), no solution (-2), gait outside library (-1),
%   completed (all 15 decisions). Trials whose warm-up failed (-10) are excluded.
% DIAGTAG (optional): results/DIAGTAG_part*.csv, the same trials re-run with the event/exit-status columns
% (opt_exit, ie_seq, dt_last); their rows replace the main rows of the same (method, trial), and the falls are
% then split by how they happened:
%   scuff     err 8: the old stance foot touches down again < 20 ms after impact (a simulator event, not a fall;
%             Liu's recorded data never shows it)
%   forward   err 3 (y2 > pi at touchdown), 5, or event 5 (theta = 3pi/2)
%   backward  err 4, 6, or err 8 with y1 < 0 or event 3/4 (stalls or rolls back)
%   other     any other err 8
% and, for the proposed method, by whether fmincon had certified the failing decision (exit 'converged' or
% 'feasible_stop': all of Liu's safety constraints satisfied).
here = fileparts(mfilename('fullpath'));
D = load_parts(fullfile(here, 'results'), tag);
fprintf('%s: %d rows\n', tag, height(D));
if nargin > 1
    G = load_parts(fullfile(here, 'results'), diagtag);
    key = @(T) T.method + "/" + string(T.trial);
    kd = unique(key(G));
    old = D(ismember(key(D), kd), :);
    D = [D(~ismember(key(D), kd), :); G(:, D.Properties.VariableNames)];
    D.opt_exit = strings(height(D), 1); D.ie_seq = strings(height(D), 1); D.dt_last = nan(height(D), 1);
    D(end-height(G)+1:end, {'opt_exit', 'ie_seq', 'dt_last'}) = G(:, {'opt_exit', 'ie_seq', 'dt_last'});
    same = height(old) == height(G) && isequal(sortrows(old(:, {'method', 'trial', 'k', 'err'})), sortrows(G(:, {'method', 'trial', 'k', 'err'})));
    fprintf('%s: %d re-run (method, trial) pairs; outcomes identical to the main run: %d\n', diagtag, numel(kd), same);
end
fprintf('\n%-9s %6s %16s %8s %8s %10s %12s %12s %10s\n', 'method', 'trials', 'falls (95% CI)', 'err 1', ...
    'no sol', 'completed', 'opt median', 'opt mean', 'speed err');
S = struct();
for m = unique(D.method).'
    d = D(D.method == m, :);
    trials = unique(d.trial);
    L = d([], :);
    for i = 1:numel(trials)
        r = d(d.trial == trials(i), :);
        L = [L; r(end, :)]; %#ok<AGROW>
    end
    L = L(L.err ~= -10, :);
    n = height(L);
    F = L(L.err >= 3 & L.err <= 8, :);
    [lo, hi] = wilson(height(F), n);
    done = sum(L.k == 15 & (L.err == 0 | L.err == 2));
    r = d(d.err ~= -10, :);
    serr = mean(abs(r.speed - r.v_des), 'omitnan');
    fprintf('%-9s %6d %4d (%4.1f-%4.1f%%) %8d %8d %10d %10.3f s %10.3f s %8.3f m/s\n', m, n, height(F), 100*lo, ...
        100*hi, sum(L.err == 1), sum(L.err == -2), done, median(r.t_opt), mean(r.t_opt), serr);
    S.(m) = struct('trials', n, 'falls', height(F), 'ci', [lo hi], 'err1', sum(L.err == 1), ...
        'nosol', sum(L.err == -2), 'completed', done, 't_opt_median', median(r.t_opt), ...
        't_opt_mean', mean(r.t_opt), 'speed_err', serr, 'fell_trials', F.trial.');
    if ismember('ie_seq', F.Properties.VariableNames) && all(F.ie_seq ~= "")
        c = arrayfun(@(i) fall_kind(F(i, :)), (1:height(F)).');
        real = c ~= "scuff";
        [lo2, hi2] = wilson(sum(real), n);
        fprintf('%9s   falls by kind: forward %d, backward %d, scuff %d, other %d -> excluding scuffs: %d (%.1f-%.1f%%)\n', ...
            '', sum(c == "forward"), sum(c == "backward"), sum(c == "scuff"), sum(c == "other"), sum(real), 100*lo2, 100*hi2);
        if m == "proposed"
            cert = ismember(F.opt_exit, ["converged", "feasible_stop"]);
            fprintf('%9s   certified by fmincon when it fell: %d of %d (excluding scuffs: %d of %d)\n', '', ...
                sum(cert), height(F), sum(cert & real), sum(real));
        end
        S.(m).fall_kind = c.'; S.(m).falls_excl_scuff = sum(real);
    end
end
fprintf('\nwarm-up failures (excluded): %d trials\n', numel(unique(D.trial(D.err == -10))));
fprintf('paper: naive falls 2%%, proposed 0%%; optimizer time naive 0.01 s, proposed 0.11 s\n');
end

function D = load_parts(folder, tag)
f = dir(fullfile(folder, [tag '_part*.csv']));
D = [];
for i = 1:numel(f)
    file = fullfile(f(i).folder, f(i).name);
    o = detectImportOptions(file, 'Delimiter', ',');
    o = setvartype(o, intersect({'method', 'opt_exit', 'ie_seq'}, o.VariableNames), 'string');   % "1-2-1" is not a date
    D = [D; readtable(file, o)]; %#ok<AGROW>
end
end

function c = fall_kind(r)
ev = split(r.ie_seq, "-");
if r.err == 8 && numel(ev) == 2 && ev(2) == "1" && r.dt_last < 0.02
    c = "scuff";
elseif ismember(r.err, [3 5 7]) || contains(r.ie_seq, "5")
    c = "forward";
elseif ismember(r.err, [4 6]) || r.y1n < 0 || contains(ev(end), ["3", "4"])
    c = "backward";
else
    c = "other";
end
end

function [lo, hi] = wilson(k, n)
z = 1.96; p = k / n; c = (p + z^2/(2*n)) / (1 + z^2/n); h = z * sqrt(p*(1-p)/n + z^2/(4*n^2)) / (1 + z^2/n);
lo = max(0, c - h); hi = min(1, c + h);
end
