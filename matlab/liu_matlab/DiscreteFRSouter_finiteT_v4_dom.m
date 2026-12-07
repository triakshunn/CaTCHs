function [out] = DiscreteFRSouter_finiteT_v4_dom( T, k, y0, y, Dyn_lb, Dyn_ub, hY, hX0, hK, dl_y, dl_all, d, hA )
% Liu's Step4.FRS/DiscreteFRSouter_finiteT_v4 with part 1's start set given by hA (and without its mesh plot).
[out1] = DiscreteFRSouter_finiteT_v4_part1_dom( T, k, y0, y, Dyn_lb, Dyn_ub, hY, hK, dl_y, d, hA );
[out] = DiscreteFRSouter_finiteT_v4_part2( T, k, y0, y, Dyn_lb, Dyn_ub, hY, hX0, out1.w, dl_all, d );
end
