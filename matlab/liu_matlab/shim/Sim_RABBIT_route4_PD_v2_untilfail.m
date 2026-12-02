function [tout, yout, ie] = Sim_RABBIT_route4_PD_v2_untilfail(q0, dq0, p1, p2)
% Missing from Liu's release. Sim_RABBIT_walking.m calls it only after a forward fall at touchdown (err = 3),
% to log the rest of the fall; err is already set and the step loop breaks right after, so it changes no
% decision or error code. Liu ships Step2.Walking_Controller/Sim_RABBIT_fail.m with the same signature and
% purpose (continue a failed step until it ends), so we use that.
[tout, yout, ie] = Sim_RABBIT_fail(q0, dq0, p1, p2);
end
