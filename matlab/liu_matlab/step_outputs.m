function out = step_outputs(info)
% Liu's four safety outputs for one decision step, from the info struct of Sim_RABBIT_walking:
%   info(1): mid-stance i -> touchdown (state before the reset map), info(2): touchdown -> mid-stance i+1.
%   y1 = dth at mid-stance i+1, y2 = swing-leg angle phi at touchdown, y3/y4 = min/max stance angle over the step
%   (theta of the old stance leg in info(1), of the new stance leg in info(2)).
th = @(Y) Y(:,3) + Y(:,4) + Y(:,5)/2;
Y1 = info(1).state; out.y2 = Y1(end,3) + Y1(end,6) + Y1(end,7)/2;
if numel(info) >= 2
    Y2 = info(2).state; out.y1 = Y2(end,10) + Y2(end,11) + Y2(end,12)/2;
    allth = [th(Y1); th(Y2)];
else
    out.y1 = nan; allth = th(Y1);
end
out.y3 = min(allth); out.y4 = max(allth);
end
