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
function newX = update_female(Member, Nm, i, D, ASF)

    mate = RouletteWheelSelection([Member(1:Nm).Cost]);
    newX = Member(i).X + (randn(1, D) * .8 * ASF) .* (Member(mate).X - Member(i).X);

end
