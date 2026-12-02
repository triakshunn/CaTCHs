function build_mex()
% Same as build_mex.sh, but through MATLAB's own `mex` (any OS with a configured C++ compiler; `mex -setup C++`).
% Not used on the reference Mac (mex is blocked there until the Xcode license is accepted); untested on Windows.
here = fileparts(mfilename('fullpath'));
repo = getenv('TA_REPO'); if isempty(repo), repo = fullfile(here, '..', '..', 'third_party', 'TA_GaitDesign'); end
src = fullfile(repo, 'Utils', 'Dynamics'); spot = fullfile(repo, 'Utils', 'spotless', 'mex'); out = fullfile(here, 'mex');
if ~isfolder(out), mkdir(out); end
f = dir(fullfile(src, '*.cc'));
for i = 1:numel(f)
    mex('-silent', '-outdir', out, ['-I' src], fullfile(src, f(i).name));
end
mex('-silent', '-outdir', out, fullfile(spot, 'spot_gset.c'));
mex('-silent', '-outdir', out, fullfile(spot, 'spot_mex_msspoly_check_canonical.cpp'));
for g = {'combine_powers', 'combine_coeffs'}
    mex('-silent', '-outdir', out, fullfile(spot, ['spot_mex_msspoly_make_canonical_' g{1} '.cpp']), ...
        fullfile(spot, 'spot_mex_helpers.cpp'));
end
fprintf('built %d MEX files in %s\n', numel(dir(fullfile(out, ['*.' mexext]))), out);
end
