function run_trials(specfile, idx, outfile, methods)
% Liu's closed loop (Step6.MPC/run_Example_*.m) on rows idx of a make_specs trial list, for each method from the
% same warmed-up start. At each mid-stance: his optimizer (online_opt_speedtracker = 'proposed',
% online_opt_naive = 'naive'), then Sim_RABBIT_walking with P(i); stop when err is not 0 or 2, as his loops do.
% Choices the paper leaves open (made here):
%   - 15 decisions (his examples and Fig. 3); desired speed ref(k:k+2) as in his examples;
%   - start: the mid-stance state y_minus of his recorded data (Step3.Dynamics_Bounds/Sim_results.mat) whose gait
%     k_minus is nearest P0 (scaled as in his MPC), then 2 warm-up steps on P0; if the warm-up fails, the next
%     nearest record (up to 5). P(0) = P0 for the proposed method's gait-change constraint. (His no-argument
%     initial condition of Sim_RABBIT_walking, Bezier at s = 0.5, fails within 2 steps on most gaits below 0.8 m/s.)
%   - fmincon's initial guess for P(i): linear in the desired speed through his two hard-coded guesses,
%     (0.3, 0.1) at 0.3 m/s and (1.5, 0.4) at 1.65 m/s.
% Writes one row per decision to outfile. Error codes: Sim_RABBIT_walking's (0-8), -1 gait outside the library,
% -2 no solution returned (his scripts stop there), -10 warm-up failed (trial not run). Run setup_mac first.
if nargin < 4, methods = {'naive', 'proposed'}; end
NSTEP = 15;
spec = readmatrix(specfile); spec = spec(idx, :);
fid = fopen(outfile, 'w');
here = pwd; cd(fileparts(which('online_opt_speedtracker')));   % his optimizers `load online_para` from the cwd
cleanup = onCleanup(@() cd(here));
R = load('Sim_results.mat'); R = R.result;
B = load('my_bnd.mat'); K = (reshape([R.k_minus], 2, []).' - B.p_mid) * 2 ./ B.p_scale;
fprintf(fid,'method,trial,k,v1,v2,v_des,y1,p1m,p2m,p1,p2,p1n,p2n,p1nn,p2nn,warn,err,y1n,y2,y3,y4,speed,t_opt,t_sim,opt_exit,ie_seq,dt_last\n');
for j = 1:size(spec, 1)
    t = spec(j, 1); v1 = spec(j, 2); v2 = spec(j, 3); P0 = spec(j, 4:5);
    ref = [repmat(v1, 4, 1); repmat(v2, NSTEP - 2, 1)];
    [q00, dq00, ok] = warm_start(P0, R, K, B);
    for m = methods
        if ~ok
            fprintf(fid, '%s,%d,0,%.10g,%.10g,nan,nan,%.10g,%.10g,nan,nan,nan,nan,nan,nan,0,-10,nan,nan,nan,nan,nan,nan,nan,,,nan\n', ...
                m{1}, t, v1, v2, P0);
            continue;
        end
        q0 = q00; dq0 = dq00; P = P0;
        for k = 1:NSTEP
            preP = P; dth0 = dq0(3) + dq0(4) + dq0(5)/2;
            guess = [0.3, 0.1] + (ref(k) - 0.3) / (1.65 - 0.3) * ([1.5, 0.4] - [0.3, 0.1]);
            warn = 0; Pout = nan(1, 6); t_sim = nan; err = 0; msg = '';
            tic;
            if dth0 < 0
                Pn = [];                                   % both of his optimizers refuse y1 < 0
            elseif strcmp(m{1}, 'proposed')
                msg = evalc('[Pn, warn] = online_opt_speedtracker(dth0, ref(k:k+2), 100, preP, guess);');
            else
                msg = evalc('Pn = online_opt_naive(dth0, ref(k:k+2), 100, guess'');');
            end
            t_opt = toc; ox = exit_class(msg);
            if isempty(Pn)
                err = -2;
            elseif isempty(FindBezTraj(Pn(1), Pn(2)))
                err = -1; Pout = Pn(:)';
            else
                Pout = Pn(:)'; P = Pout(1:2);
                tic; [~, ~, info, err] = Sim_RABBIT_walking(q0, dq0, P(1), P(2), 0); t_sim = toc;
            end
            if err < 0
                fprintf(fid, '%s,%d,%d,%.10g,%.10g,%.10g,%.10g,%.10g,%.10g,%.10g,%.10g,%.10g,%.10g,%.10g,%.10g,%d,%d,nan,nan,nan,nan,nan,%.4f,nan,%s,,nan\n', ...
                    m{1}, t, k, v1, v2, ref(k), dth0, preP, Pout, warn, err, t_opt, ox);
                break;
            end
            o = step_outputs(info);
            speed = nan;
            if numel(info) >= 2
                speed = (info(2).state(end, 1) - info(1).state(1, 1)) / info(2).time(end);   % his speed_hist
            end
            fprintf(fid, '%s,%d,%d,%.10g,%.10g,%.10g,%.10g,%.10g,%.10g,%.10g,%.10g,%.10g,%.10g,%.10g,%.10g,%d,%d,%.10g,%.10g,%.10g,%.10g,%.10g,%.4f,%.4f,%s,%s,%.4f\n', ...
                m{1}, t, k, v1, v2, ref(k), dth0, preP, Pout, warn, err, o.y1, o.y2, o.y3, o.y4, speed, t_opt, t_sim, ...
                ox, ie_seq(info), info(end).time(end) - info(end).time(1));
            if numel(info) < 2 || (err ~= 0 && err ~= 2)
                break;
            end
            q0 = info(2).state(end, 1:7).'; dq0 = info(2).state(end, 8:14).';
        end
        fprintf('trial %d %s: %d decisions, err %d\n', t, m{1}, k, err);
    end
end
fclose(fid);
end

function [q0, dq0, ok] = warm_start(P, R, K, B)
% Recorded mid-stance state nearest gait P (R = his Sim_results, K = their gaits k_minus scaled), then 2 steps on P.
[~, order] = sort(sum((K - (P - B.p_mid) * 2 ./ B.p_scale).^2, 2));
for r = order(1:5).'
    y = R(r).y_minus; q0 = y(1:7); dq0 = y(8:14); ok = true;
    for w = 1:2
        [~, ~, info, err] = Sim_RABBIT_walking(q0, dq0, P(1), P(2), 0);
        if numel(info) < 2 || (err ~= 0 && err ~= 2), ok = false; break; end
        q0 = info(2).state(end, 1:7).'; dq0 = info(2).state(end, 8:14).';
    end
    if ok
        fprintf('start: record %d, gait %s\n', r, mat2str(R(r).k_minus, 3));
        return;
    end
end
end

function out = step_outputs(info)
% Liu's safety outputs for one decision: info(1) mid-stance i -> touchdown, info(2) touchdown -> mid-stance i+1.
%   y1 = dtheta at mid-stance i+1, y2 = swing-leg angle phi at touchdown, y3/y4 = min/max stance angle theta.
th = @(Y) Y(:, 3) + Y(:, 4) + Y(:, 5)/2;
Y1 = info(1).state; out.y2 = Y1(end, 3) + Y1(end, 6) + Y1(end, 7)/2;
if numel(info) >= 2
    Y2 = info(2).state; out.y1 = Y2(end, 10) + Y2(end, 11) + Y2(end, 12)/2;
    allth = [th(Y1); th(Y2)];
else
    out.y1 = nan; allth = th(Y1);
end
out.y3 = min(allth); out.y4 = max(allth);
end

function c = exit_class(msg)
% fmincon's exit status from the message his optimizers print (Display is left at its default there).
if isempty(msg), c = 'none';                                                         % optimizer not called
elseif contains(msg, 'Local minimum found that satisfies the constraints'), c = 'converged';      % exitflag 1
elseif contains(msg, 'Local minimum possible. Constraints satisfied'), c = 'feasible_stop';       % exitflag 2
elseif contains(msg, 'infeasible point') || contains(msg, 'No feasible solution'), c = 'infeasible'; % exitflag -2
elseif contains(msg, 'Solver stopped prematurely'), c = 'stopped';                                % exitflag 0
else, c = 'other';
end
end

function s = ie_seq(info)
% Events ending each simulated segment, e.g. 1-2-1 = touchdown, mid-stance, touchdown ('x' = no event in 5 s).
e = cell(1, numel(info));
for i = 1:numel(info)
    if isempty(info(i).ie), e{i} = 'x'; else, e{i} = char(strjoin(string(info(i).ie(:).'), '+')); end
end
s = strjoin(e, '-');
end
