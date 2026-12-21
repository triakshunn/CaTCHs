% Plan step R5b: B1_low of dynamics_error_bound.mat (current folder) in online_para.mat's polynomial form, as
% gen_online_parameter.m exports B2-B4, saved as B1_low.mat beside it for the exact first-step check in mpc/liu_mpc.py.
% Dec 17: B1_upp too, the same way, as B1_upp.mat (variable B1), for the exact 3-step reach rows (trials.py --reach3).
load dynamics_error_bound.mat
X = xB1_low;
[x,p,M] = decomp(B1_low);
df = diff(B1_low,X([2,3]))';
[dx,dp,dM] = decomp(df);
B1.f.p = match_x(x,X,p);
B1.f.M = M;
B1.df.p = match_x(dx,X,dp);
B1.df.M = dM;
B1.x = X;
B1.state_info = B1_state_info;
save B1_low.mat B1
X = xB1_upp;
[x,p,M] = decomp(B1_upp);
df = diff(B1_upp,X([2,3]))';
[dx,dp,dM] = decomp(df);
B1.f.p = match_x(x,X,p);
B1.f.M = M;
B1.df.p = match_x(dx,X,dp);
B1.df.M = dM;
B1.x = X;
save B1_upp.mat B1
