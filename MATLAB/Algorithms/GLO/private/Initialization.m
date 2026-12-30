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
function Group = Initialization(Sol, N)

    % Group 1: one-male    Group 2: multi-male   Group 3: all-male
    Groupsizes = cumsum([floor(N/3), floor(N/3), N-2*floor(N/3)]);
    Group(1).Member = Sol(1:Groupsizes(1));
    Group(2).Member = Sol(Groupsizes(1)+1:Groupsizes(2));
    Group(3).Member = Sol(Groupsizes(2)+1:Groupsizes(3));

    for i = 1 : 3
        % Find alpha in each group
        [~,ind] = sort([Group(i).Member.Cost]);
        Group(i).Member = Group(i).Member(ind);
        Group(i).Alpha = Group(i).Member(1);
    end

end
