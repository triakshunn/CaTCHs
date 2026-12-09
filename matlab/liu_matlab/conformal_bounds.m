function conformal_bounds(work, steps_csv, alphas, out_root, stalls)
% Plan steps 2a-2b and R1: split-conformal bounds in Liu's form, built on his bounds rebuilt from the fit split (experiments/liu_step3.py).
% stalls = 'out' (default, revised plan R1): the bands cover successful steps only. Backward stalls are left out of the
%   calibration (the stall check, experiments/stall_check.py, covers them) and every output uses a constant scale.
%   Writes <out_root>/liu_confout_aXX/.
% stalls = 'in' (the Dec 3 sets): backward stalls count as y1(i+1) <= 0, and y1's scale widens where steps stall,
%   s1(x) = s1*(C0 + h(x)^2) > 0, h quadratic in scaled (y1, P), least squares on the fit split. Writes <out_root>/liu_conf_aXX/.
% Each folder (dynamics_error_bound.mat, SBM_model_scaled.mat, conformal_info.mat) is ready for
% experiments/liu_steps4to6.py --tag confout_aXX (or conf_aXX) --dom.
% Bounds: B1_upp + t*s1(x), B1_low - t*s1(x), B2_upp + t*s2, B3_low - t*s3, B4_upp + t*s4, s_j = std of the fit split's residuals.
% Score of a step = the smallest t that covers it, max over the four outputs: one t, one per-step guarantee P(miss) <= alpha.
%   completed steps (err 0-2): every output.  td_forward: y2.  seg2_swing_retouch, seg2_scuff_stuck: left out (scuffs, reported apart).
%   backward failures (stall, back through pi, timeout): 'in' y1(i+1) censored at <= 0 (W2's deficit when it has one), plus y2
%   if it touched down; 'out' left out.  Any other failure: +Inf.
%   'in': t is never below the value at which B1's band would invert at a data point. 'out': t may be negative (a band narrower
%   than Liu's envelope); the share of test steps where B1's band then inverts is printed.
if nargin < 5, stalls = 'out'; end
in = strcmp(stalls, 'in'); C0 = 0.2;
load(fullfile(work, 'dynamics_error_bound.mat')); load(fullfile(work, 'SBM_model_scaled.mat')); load('my_bnd.mat');
T = readtable(steps_csv, 'TextType', 'string');
y1 = (T.y1' - dth_mid)*2/dth_scale; P = ((T{:, {'p1', 'p2'}} - p_mid).*2./p_scale)'; p2m = (T.p2m' - p_mid(2))*2/p_scale(2);
th = @(v) (v' - th_mid)*2/th_scale; y1n = (T.y1n' - dth_mid)*2/dth_scale; y1zero = (0 - dth_mid)*2/dth_scale;
ev = @(f, x, pts) full(double(msubs(f, x, pts))); X = [y1; P];
yh = [ev(f_y1hat, xf_yihat, X); ev(f_y2hat, xf_yihat, X); ev(f_y3hat, xf_yihat, X); ev(f_y4hat, xf_yihat, X)];
b1u = ev(B1_upp, xB1_upp, X); b1l = ev(B1_low, xB1_low, X); b2u = ev(B2_upp, xB2_upp, [p2m; y1; P(2, :)]);
b3l = ev(B3_low, xB3_low, X); b4u = ev(B4_upp, xB4_upp, X);
r = [y1n - yh(1, :); th(T.y2) - yh(2, :); th(T.y3) - yh(3, :); th(T.y4) - yh(4, :)];
done = ismember(T.err', [0 1 2]); why = T.why';
back = ~done & (contains(why, 'stall') | contains(why, 'back_through_pi') | contains(why, 'timeout'));
fwd = why == "td_forward"; scuff = why == "seg2_swing_retouch" | why == "seg2_scuff_stuck"; other = ~done & ~back & ~fwd & ~scuff;
keep = ~scuff & (in | ~back);                                          % steps the calibration and test cover
fit = T.split' == "fit"; cal = T.split' == "cal" & keep; test = T.split' == "test" & keep;
s = std(r(:, fit & done), 0, 2)';
E = -inf(4, height(T));                                                % how far each bound must move to cover the step
E(1, done) = max(r(1, done) - b1u(done), b1l(done) - r(1, done));
if in, y1c = y1n; y1c(back & isnan(y1c)) = y1zero; E(1, back) = (yh(1, back) + b1l(back)) - y1c(back); end
has2 = ~isnan(r(2, :)) & (done | fwd | (in & back)); E(2, has2) = r(2, has2) - b2u(has2);
E(3, done) = b3l(done) - r(3, done); E(4, done) = r(4, done) - b4u(done);
Q = @(x) [ones(1, size(x, 2)); x; x(1, :).^2; x(1, :).*x(2, :); x(1, :).*x(3, :); x(2, :).^2; x(2, :).*x(3, :); x(3, :).^2];
h = zeros(10, 1); s1x = s(1)*ones(1, height(T));
if in
   m = fit & (done | back) & ~scuff;
   h = Q(X(:, m))' \ sqrt(max(E(1, m), 0)/s(1))';
   s1x = s(1)*(C0 + (h'*Q(X)).^2);
end
S = max([E(1, :)./s1x; E(2:4, :)./s(2:4)'], [], 1); S(other) = inf;
Sc = sort(S(cal)); n = numel(Sc); d = done | (in & back);
tmin = -inf; if in, tmin = max(-(b1u(d) - b1l(d))./(2*s1x(d))); end
pass = @(t) (yh(1, :) + b1l - t*s1x >= y1zero) & (yh(2, :) + b2u + t*s(2) <= 0) & (yh(3, :) + b3l - t*s(3) >= -pi/2 + 1e-4) ...
           & (yh(4, :) + b4u + t*s(4) <= pi/2 - 1e-4);
fprintf('stalls %s: cal %d steps (%d left out: scuffs, plus stalls for out); Liu rebuilt (t = 0): test miss %.2f%%, 1-step constraints pass %.1f%% of cal\n', ...
       stalls, n, sum(T.split' == "cal" & ~keep), 100*mean(S(test) > 0), 100*mean(pass(0) & cal)/mean(cal));
prefix = 'liu_confout_a'; if in, prefix = 'liu_conf_a'; end
for al = alphas
   k = ceil((n + 1)*(1 - al)); t = inf; if k <= n, t = max(Sc(k), tmin); end
   ok = pass(t);
   fprintf('alpha %.3f: t %+.3f | test miss %.2f%% | 1-step pass %.1f%% of cal | of passing test steps, %.1f%% fail | B1 band inverted at %.1f%% of test steps\n', ...
           al, t, 100*mean(S(test) > t), 100*mean(ok & cal)/mean(cal), 100*mean(~done(ok & test)), 100*mean(b1u(test) - b1l(test) + 2*t*s1x(test) < 0));
   if isinf(t), continue; end
   pc = 100*al; tag = sprintf('%02d', round(pc));                 % 0.005 -> 0p5 (round would give 01, the 1% set's name)
   if abs(pc - round(pc)) > 1e-9, tag = strrep(sprintf('%g', pc), '.', 'p'); end
   out = fullfile(out_root, [prefix tag]); mkdir(out);
   Bk = {B1_upp, B1_low, B2_upp, B3_low, B4_upp};
   if in
      Qm = @(x) [1; x; x(1)^2; x(1)*x(2); x(1)*x(3); x(2)^2; x(2)*x(3); x(3)^2];
      B1_upp = B1_upp + t*s(1)*(C0 + (h'*Qm(xB1_upp))^2); B1_low = B1_low - t*s(1)*(C0 + (h'*Qm(xB1_low))^2);
   else
      B1_upp = B1_upp + t*s(1); B1_low = B1_low - t*s(1);
   end
   B2_upp = B2_upp + t*s(2); B3_low = B3_low - t*s(3); B4_upp = B4_upp + t*s(4);
   save(fullfile(out, 'dynamics_error_bound.mat'), 'B1_low', 'B1_upp', 'xB1_low', 'xB1_upp', 'degree_B1_upplow', 'B1_state_info', ...
        'B2_upp', 'xB2_upp', 'degree_B2_upp', 'B2_state_info', 'B3_low', 'xB3_low', 'degree_B3_low', 'B3_state_info', ...
        'B4_upp', 'xB4_upp', 'degree_B4_upp', 'B4_state_info');
   copyfile(fullfile(work, 'SBM_model_scaled.mat'), out);
   save(fullfile(out, 'conformal_info.mat'), 'al', 't', 's', 'h', 'C0', 'n', 'stalls');
   [B1_upp, B1_low, B2_upp, B3_low, B4_upp] = Bk{:};
end
end
