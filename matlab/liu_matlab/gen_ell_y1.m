% Our addition (Dec 8): Liu's Step 5 set inclusion (gen_ell_y3y4.m, same program and degree) for y1.
%   ell_y1(P) >= 0  =>  yhat1(y1,P) + B1_low(y1,P) >= 0 rad/s  for every y1(i) in [0, 0.8 scaled] = [0, 3.6] rad/s,
% so y1 stays >= 0 after any plan gait P(i+1), P(i+2) whatever y1 it starts from. Liu gets y1 >= 0 over the N steps from
% row 6 (his FRS-based ell); with --exact that row checks P(i) alone, and this certifies the plan gaits (online_opt_stall.m
% with y1_file, trials.py --plan-domain), which then range over the gait domain as in Liu's (OL), not his code's disc P'.
% Run in a bound set's folder (dynamics_error_bound.mat there; SBM_model_scaled, my_bnd, ind_Pspace on the path).
% Writes ell_y1_fun_deg12.mat and ell_y1_online.mat (L1, online_para.mat's polynomial form, as gen_online_parameter.m
% exports ell_y3). Prints, on a 61 x 61 grid of the gait domain (scaled P with g_Pspace >= 1, where Liu's ell's are
% computed): the share with ell_y1 >= 0, the share the new rows exclude beyond ell_y3, ell_y4 (when
% ell_y3y4_fun_deg12.mat is there), and the true minimum of yhat1 + B1_low over it x [0, 3.6] rad/s, in rad/s.
load SBM_model_scaled.mat
load dynamics_error_bound.mat
load my_bnd.mat
load ind_Pspace.mat

P = msspoly('p',2);    % P
y1 = msspoly('dth',1); % y1
x = [y1; P];
x_ell_y1 = P;
f_y1hat = subs(f_y1hat,xf_yihat,x);
B1_low = subs(B1_low,xB1_low,x);
g_Pspace = subs(g_Pspace,x_Pspace,P);
zero_y1 = (0-dth_mid)/dth_scale*2;
epsilon = 0.001;
hy1 = (y1-zero_y1)*(0.8-y1);
f_y1 = [f_y1hat+B1_low-zero_y1-epsilon;
        g_Pspace-1];

d = 12;
prog = spotsosprog;
prog = prog.withIndeterminate(x);
[prog,ell_y1] = prog.newFreePoly(monomials(x_ell_y1,0:d));
prog = prog.withSOS(1-ell_y1);
[prog,s1] = prog.newFreePoly(monomials(x,0:d-10),length(f_y1));
[prog,s2] = prog.newFreePoly(monomials(x,0:d),length(f_y1));
[prog,shy1] = prog.newFreePoly(monomials(x,0:d-2),length(f_y1));
for i = 1:length(f_y1)
    prog = prog.withSOS(s1(i));
    prog = prog.withSOS(s2(i));
    prog = prog.withSOS(shy1(i));
    prog = prog.withSOS(s1(i)*f_y1(i) - s2(i)*(y1-zero_y1) - ell_y1 - shy1(i)*hy1);
end
spot_options = spot_sdp_default_options();
spot_options.verbose = 1;
sol = prog.minimize(-moments(ell_y1,x_ell_y1), @spot_mosek_sos, spot_options);
ell_y1 = sol.eval(ell_y1);
sol_y1_state = sol.info.solverInfo.itr.solsta;
ell_y1_state_info = 'P';
save(sprintf('ell_y1_fun_deg%d.mat', d), 'ell_y1', 'x_ell_y1', 'ell_y1_state_info')
[xm,pm,Mm] = decomp(ell_y1);
[dxm,dpm,dMm] = decomp(diff(ell_y1,x_ell_y1)');
L1.f.p = match_x(xm,x_ell_y1,pm);
L1.f.M = Mm;
L1.df.p = match_x(dxm,x_ell_y1,dpm);
L1.df.M = dMm;
L1.x = x_ell_y1;
L1.state_info = 'p1,p2';
save ell_y1_online.mat L1

% check on the gait domain (g_Pspace >= 1)
temp = linspace(-1,1,61);
[xx,yy] = ndgrid(temp,temp);
xy = [xx(:),yy(:)]';
inK = full(double(msubs(g_Pspace,P,xy))) >= 1;              % msubs gives sparse values
ok1 = full(double(msubs(ell_y1,P,xy))) >= 0;
fprintf('ell_y1 (%s): >= 0 on %.1f%% of the gait domain\n', sol_y1_state, 100*mean(ok1(inK)));
if isfile('ell_y3y4_fun_deg12.mat')
    E = load('ell_y3y4_fun_deg12.mat');
    ok34 = full(double(msubs(E.ell_y3,E.x_ell_y3,xy))) >= 0 & full(double(msubs(E.ell_y4,E.x_ell_y4,xy))) >= 0;
    fprintf('ell_y3 and ell_y4 >= 0 on %.1f%% of it; the y1 rows exclude %.1f%% of it beyond them\n', ...
            100*mean(ok34(inK)), 100*mean(ok34(inK) & ~ok1(inK)));
end
Y = linspace(zero_y1, 0.8, 37);
lo = inf;
for yv = Y
    lo = min(lo, full(min(double(msubs(f_y1hat+B1_low, x, [repmat(yv,1,sum(inK)); xy(:,inK)])))));
end
fprintf('true min of yhat1 + B1_low over the gait domain x [0, 3.6] rad/s (grid): %+.3f rad/s\n', (lo-zero_y1)*dth_scale/2);


%% moment function (gen_ell_y3y4.m's): integral of a polynomial p(P(i)) w.r.t. Lebesgue measure over \mathcal{P}
function l = moments(p,x)
    pt =  [-0.8775   -0.7039;
     0.8881    0.7498;
   -0.8775   -0.6538;
   -0.1223    0.7498;
   -0.7346   -0.7039;
    0.8881    0.2986];
    l = subs(integral(p,x(1)),x(1),pt(2,1)) - subs(integral(p,x(1)),x(1),pt(1,1));
    l = subs(integral(l,x(2)),x(2),pt(2,2)) - subs(integral(l,x(2)),x(2),pt(1,2));
    s1 = (pt(4,2)-pt(3,2))/(pt(4,1)-pt(3,1));
    t1 = subs(integral(p,x(1)), x(1), (x(2)-pt(3,2))/s1+pt(3,1) ) - subs(integral(p,x(1)), x(1), pt(1,1));
    t1 = subs(integral(t1,x(2)),x(2),pt(4,2)) - subs(integral(t1,x(2)),x(2),pt(3,2));
    s2 = (pt(6,2)-pt(5,2))/(pt(6,1)-pt(5,1));
    t2 = subs(integral(p,x(1)),x(1),pt(2,1)) - subs(integral(p,x(1)),x(1),(x(2)-pt(5,2))/s2+pt(5,1));
    t2 = subs(integral(t2,x(2)),x(2),pt(6,2)) - subs(integral(t2,x(2)),x(2),pt(5,2));
    l = l - t1 - t2;
end
