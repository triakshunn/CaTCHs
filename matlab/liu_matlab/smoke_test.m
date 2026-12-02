% Smoke test: path, dynamics sanity (gravity sign, symmetry), one walking step on Liu's example IC.
setup_liu;
fprintf('RABBIT resolves to: %s\n', which('RABBIT'));
r = RABBIT(which('five_link_walker.urdf'));
q0 = [0,0.693374218246076,0.323279209010822,2.36287849262207,1.03743346468823,2.79486680505606,1.07713719714608].';
dq0 = [1.43439702458653,0.114754525860054,-0.0994226913800137,2.66689445269301,-1.03494098801163,-4.03811062635543,3.03124194921512].';
M = r.calcMassMatrix(q0); F0 = r.calcDriftVector(q0, 0*dq0);
fprintf('M symmetric: %g, min eig %.4f; total mass from M(1,1) = %.3f kg; F(z) at rest = %.3f N (expect -m g)\n', ...
    norm(M - M'), min(eig(M)), M(1,1), F0(2));
tic; [t, y, info, err] = Sim_RABBIT_walking(q0, dq0, 1.5150, 0.4365, 0); toc
fprintf('err = %d, %d segments, ie = %s; dth at end = %.4f\n', err, numel(info), mat2str([info.ie]), ...
    y(end,10) + y(end,11) + y(end,12)/2);
