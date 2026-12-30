%__________________________________________________________________ %
%                                                                   %
%                                                                   %
%                    Gray Langurs Optimizer (GLO)                   %
%                                                                   %
%                                                                   %
%               Developed in MATLAB R2024b (MacOs-Monterey)         %
%                                                                   %
%                                                                   %
%                                                                   %
%                                                                   %
%                                                                   %
%                            e-Mail                                 %
%                ---------------------------------                  %
%                         nimakhan@berkeley.edu                     %                                                                  %
%                                                                   %
%                                                                   %
%                    https://nimakhodadadi.com                      %
%                                                                   %
%                                                                   %
%                                                                   %
%                                                                   %
%                        Cite this article                          %
%       Barshandeh, S., Khodadadi, N., Abdollahzadeh, B. et al.     %
%  Gray langurs optimizer: a multi-group bio-inspired optimization  %
%               algorithm. Artif Intell Rev (2026)                  %
%           https://doi.org/10.1007/s10462-026-11529-2              %
%                                                                   %
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
function newX = update_child(Member, Nm, Nf, D, ASF, lb, ub)

    mother = randi([Nm+1 max(Nm+Nf,2)]);
    father = randi([1 Nm]);
    fi = randn(1,D) .* ASF;
    mi = 1-fi;
    newX = (fi .* Member(father).X) + (mi .* Member(mother).X) + randn(1, D) .* 0.05*ASF .* (ub-lb);  % Eq. (12)

end
