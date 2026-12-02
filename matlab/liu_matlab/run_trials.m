function run_trials(method, specfile, idx, outfile)
% Closed-loop speed-tracking trials with Liu's released code, exactly as in his Step6.MPC/run_Example_*.m loops:
% at each mid-stance solve his online program with his fmincon (online_opt_speedtracker = 'proposed',
% online_opt_naive = 'naive'), apply P(i) with Sim_RABBIT_walking, stop when err is not 0 or 2.
%   method   'proposed' | 'naive'
%   specfile CSV with trial, liu_example, p1_0, p2_0, kj   (trials/specs_*.csv)
%   idx      rows of the spec file to run (1-based)
%   outfile  per-step CSV
% Task (Liu's example, randomised): desired speed 1.65 m/s for kj steps, then 0.3 m/s; 15 decisions. fmincon's
% initial guess for P(i) is Liu's: (1.5, 0.4) while the desired speed is high, (0.3, 0.1) after the jump.
% Start: liu_example = 1 -> Liu's own initial state; otherwise mid-stance of gait P0 (Liu's no-argument recipe in
% Sim_RABBIT_walking: Bezier at s = 0.5) followed by 2 warm-up steps on P0.
setup_liu;
cd(fileparts(which('online_opt_speedtracker')));      % his optimizers `load online_para.mat` from the cwd/path
NSTEP = 15;
spec = readmatrix(specfile); spec = spec(idx, :);
LIU_Q0 = [0,0.693374218246076,0.323279209010822,2.36287849262207,1.03743346468823,2.79486680505606,1.07713719714608].';
LIU_DQ0 = [1.43439702458653,0.114754525860054,-0.0994226913800137,2.66689445269301,-1.03494098801163,-4.03811062635543,3.03124194921512].';
params = GenParams_RABBIT;
fid = fopen(outfile, 'w');
fprintf(fid, 'method,trial,k,kj,v_des,y1,p1m,p2m,p1,p2,p1n,p2n,p1nn,p2nn,warn,err,y1n,y2,y3,y4,speed,t_opt,t_sim\n');
for j = 1:size(spec, 1)
    t = spec(j, 1); liu = spec(j, 2); P = spec(j, 3:4); kj = spec(j, 5);
    ref = [repmat(1.65, kj, 1); repmat(0.3, NSTEP + 3 - kj, 1)];
    if liu
        q0 = LIU_Q0; dq0 = LIU_DQ0;
    else
        [q0, dq0, ok] = warm_start(P, params);
        if ~ok
            fprintf(fid, '%s,%d,0,%d,nan,nan,%g,%g,nan,nan,nan,nan,nan,nan,nan,-10,nan,nan,nan,nan,nan,nan,nan\n', ...
                method, t, kj, P(1), P(2));
            continue;
        end
    end
    for k = 1:NSTEP
        preP = P; dth0 = dq0(3) + dq0(4) + dq0(5)/2;
        if k <= kj, guess = [1.5, 0.4]; else, guess = [0.3, 0.1]; end
        warn = 0; Pout = nan(1, 6);
        tic;
        if dth0 < 0
            Pn = [];                                   % both of his optimizers refuse y1 < 0
        elseif strcmp(method, 'proposed')
            [Pn, warn] = online_opt_speedtracker(dth0, ref(k:k+2), 100, preP, guess);
        else
            Pn = online_opt_naive(dth0, ref(k:k+2), 100, guess');
        end
        t_opt = toc;
        if isempty(Pn)
            err = -2;                                  % no solution returned (his scripts stop here)
        elseif isempty(FindBezTraj(Pn(1), Pn(2)))
            err = -1; Pout = Pn(:)';                   % gait outside the library (his scripts error out)
        else
            Pout = Pn(:)'; P = Pout(1:2);
            tic; [~, ~, info, err] = Sim_RABBIT_walking(q0, dq0, P(1), P(2), 0); t_sim = toc;
        end
        if err < 0
            fprintf(fid, '%s,%d,%d,%d,%g,%.10g,%.10g,%.10g,%.10g,%.10g,%.10g,%.10g,%.10g,%.10g,%d,%d,nan,nan,nan,nan,nan,%.4f,nan\n', ...
                method, t, k, kj, ref(k), dth0, preP, Pout, warn, err, t_opt);
            break;
        end
        o = step_outputs(info);
        if numel(info) >= 2
            speed = (info(2).state(end,1) - info(1).state(1,1)) / info(2).time(end);   % his speed_hist formula
        else
            speed = nan;
        end
        fprintf(fid, '%s,%d,%d,%d,%g,%.10g,%.10g,%.10g,%.10g,%.10g,%.10g,%.10g,%.10g,%.10g,%d,%d,%.10g,%.10g,%.10g,%.10g,%.10g,%.4f,%.4f\n', ...
            method, t, k, kj, ref(k), dth0, preP, Pout, warn, err, o.y1, o.y2, o.y3, o.y4, speed, t_opt, t_sim);
        if numel(info) < 2 || (err ~= 0 && err ~= 2)
            break;
        end
        q0 = info(2).state(end, 1:7).'; dq0 = info(2).state(end, 8:14).';
    end
end
fclose(fid);
end

function [q0, dq0, ok] = warm_start(P, params)
% Liu's no-argument initial condition (Sim_RABBIT_walking.m lines 25-34) for gait P, then 2 steps on P.
[Bez_pts, ptime] = FindBezTraj(P(1), P(2));
[q0, dq0] = EvalBezier(Bez_pts, 0.5); dq0 = dq0 / ptime;
[p_hip, v_hip] = Joint2Hip(q0, dq0, params);
q0 = [p_hip; q0]; dq0 = [v_hip; dq0];
ok = true;
for w = 1:2
    [~, ~, info, err] = Sim_RABBIT_walking(q0, dq0, P(1), P(2), 0);
    if numel(info) < 2 || (err ~= 0 && err ~= 2), ok = false; return; end
    q0 = info(2).state(end, 1:7).'; dq0 = info(2).state(end, 8:14).';
end
end
