classdef MyFiveLinkAnimator
% Batch-mode stand-in: Liu's example scripts end with an animation (GUI). Shadowing the animator class makes that
% last call throw a known error, so the script's workspace (all results) is kept and nothing waits on a window.
    methods
        function obj = MyFiveLinkAnimator(varargin)
            error('liu_matlab:noAnimation', 'animation skipped in batch mode');
        end
    end
end
