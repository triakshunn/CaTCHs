% Run Liu's two released examples (Step6.MPC/run_Example_naive.m, run_Example_proposed.m) UNMODIFIED, keep their
% workspaces, and tabulate per-step gait, y1..y4 and error codes -> results/liu_examples.mat + printed table.
setup_liu;
here = fileparts(mfilename('fullpath'));
addpath(fullfile(here, 'noanim'), '-begin');
cd(fileparts(which('run_Example_proposed')));            % his scripts load .mat files from Step6.MPC
R = struct();
for m = {'naive', 'proposed'}
    R.(m{1}) = run_one(['run_Example_' m{1}]);
end
cd(here);
save(fullfile('results', 'liu_examples.mat'), 'R');

function S = run_one(script)
    W = exec_script(script);
    P_hist = W.P_hist; dth0_hist = W.dth0_hist; err = W.err; info_all = W.info_all; ref_speed = W.ref_speed;
    S.log = W.log;
    S.P_hist = P_hist; S.dth0_hist = dth0_hist; S.err = err; S.info_all = info_all;
    n = size(P_hist, 1); S.y = nan(n, 4);
    for k = 1:n
        o = step_outputs(info_all(k, 1:2));      % info_all is n x 2: [MS->TD, TD->MS] per step
        S.y(k, :) = [o.y1, o.y2, o.y3, o.y4];
    end
    fprintf('\n%s: %d steps, final err = %d\n', script, n, err);
    fprintf(' step  v_des   p1     p2     y1(i)   y1(i+1)  y2      y3      y4\n');
    for k = 1:n
        fprintf(' %3d  %5.2f  %5.3f  %5.3f  %6.3f  %6.3f  %6.3f  %6.3f  %6.3f%s\n', k, ref_speed(k), P_hist(k,1), ...
            P_hist(k,2), dth0_hist(k), S.y(k,1), S.y(k,2), S.y(k,3), S.y(k,4), ...
            repmat('   <- y2 > pi', 1, S.y(k,2) > pi));
    end
end

function W = exec_script(script)
    % Runs the script in this function's workspace. Liu's scripts start with `clear`, so nothing defined here
    % survives the call; the script's own variables are collected afterwards.
    log = evalc(['try, ' script ', ME = []; catch ME, end']);   % the error (if any) is caught after `clear`
    if ~isempty(ME) && ~strcmp(ME.identifier, 'liu_matlab:noAnimation') && ~contains(ME.message, 'Too many input')
        rethrow(ME);
    end
    W = struct('P_hist', P_hist, 'dth0_hist', dth0_hist, 'err', err, 'ref_speed', ref_speed, 'log', log);
    W.info_all = info_all;
end
