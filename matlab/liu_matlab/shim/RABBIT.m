classdef RABBIT < handle
% Stand-in for Liu's Utils/RABBIT.m (which inherits FROST's RobotLinks and needs Mathematica to construct).
% Sim_RABBIT_walking.m only calls configureDynamics, calcMassMatrix and calcDriftVector. In FROST these are
%   calcMassMatrix(x)      = sum over obj.MmatName_ of feval(name, x)        (system/@ContinuousDynamics)
%   calcDriftVector(x, dx) = sum over obj.FvecName_ of feval(name, x, dx)
% where the named functions are the code Liu generated with FROST/Mathematica on 1 Nov 2018 and shipped in
% Utils/Dynamics (compiled here by build_mex.sh). The minus signs (Fvec = -C(q,dq)dq - G(q)) are baked in.
% So this class evaluates exactly the same expressions FROST would; nothing is re-derived.

    properties (Constant)
        FvecNames = [arrayfun(@(k) sprintf('Ce1_vec%d_five_link_walker', k), 1:7, 'UniformOutput', false), ...
                     arrayfun(@(k) sprintf('Ce2_vec%d_five_link_walker', k), 1:7, 'UniformOutput', false), ...
                     arrayfun(@(k) sprintf('Ce3_vec%d_five_link_walker', k), 1:7, 'UniformOutput', false), ...
                     {'Ge_vec_five_link_walker'}]
    end

    methods
        function obj = RABBIT(~)            % urdf path ignored: the dynamics are already generated
        end

        function configureDynamics(~, varargin)
        end

        function M = calcMassMatrix(~, q)
            M = Mmat_five_link_walker(q);
        end

        function f = calcDriftVector(obj, q, dq)
            names = obj.FvecNames;
            f_val = zeros(7, numel(names));
            for i = 1:numel(names)
                f_val(:, i) = feval(names{i}, q, dq);
            end
            f = sum(f_val, 2);              % same reduction as FROST's calcDriftVector
        end
    end
end
