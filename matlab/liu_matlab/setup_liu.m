function setup_liu()
% Put Liu's released repo on the path (as his install.m does, minus FROST), then our stand-ins in front of it:
%   shim/  RABBIT class without FROST + the missing Sim_RABBIT_route4_PD_v2_untilfail
%   mex/   Liu's generated dynamics + spotless helpers compiled for this platform (build_mex.sh / build_mex.m)
% Liu's repo: third_party/TA_GaitDesign (git submodule), or the folder in the TA_REPO environment variable.
here = fileparts(mfilename('fullpath'));
liu = getenv('TA_REPO');
if isempty(liu), liu = fullfile(here, '..', '..', 'third_party', 'TA_GaitDesign'); end
if ~isfile(fullfile(liu, 'Step2.Walking_Controller', 'Sim_RABBIT_walking.m'))
    error('setup_liu:noRepo', 'Liu''s repo not found at %s (run: git submodule update --init)', liu);
end
addpath(genpath(liu));
rmpath(genpath(fullfile(liu, '.git')));
if ~isempty(dir(fullfile(here, 'mex', ['Mmat_five_link_walker.' mexext])))
    rmpath(fullfile(liu, 'Utils', 'Dynamics'));            % use our build instead of his Linux binaries
elseif ~isfile(fullfile(liu, 'Utils', 'Dynamics', ['Mmat_five_link_walker.' mexext]))
    error('setup_liu:noMex', 'No %s build of Liu''s dynamics: run build_mex.sh (macOS/Linux) or build_mex.m', mexext);
end
addpath(here, fullfile(here, 'mex'), fullfile(here, 'shim'), '-begin');
warning('off', 'MATLAB:dispatcher:nameConflict');
end
