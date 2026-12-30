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
function Group = Dynamism(Group, omega, phi)

    for i = 1 : 3
        members = [];
        for j = 1 : numel(Group(i).Member)
            if rand <= omega && numel(Group(i).Member) > phi
                DG = randi([setdiff(1:3,i)]);  % destination group

                % append member to destination group
                PlaceIndex = numel(Group(DG).Member) + 1;
                Group(DG).Member(PlaceIndex).X = Group(i).Member(j).X;
                Group(DG).Member(PlaceIndex).Cost = Group(i).Member(j).Cost;

                members = [members j];  %#ok
                if numel(Group(i).Member)-numel(members) < 5
                    break;
                end
            end
        end

        % Remove members from the group
        if numel(members) > 0
            Group(i).Member(members) = [];
        end
    end

end
