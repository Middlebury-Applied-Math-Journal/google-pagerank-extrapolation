
function xhat = aitken_step(x0, x1, x2, eps_den)
%
% Aitken extrapolation of three consecutive power iterates.
%
%   xhat = aitken_step(x0, x1, x2, eps_den)
%
% Inputs:
%       x0, x1, x2   Three consecutive iterates, oldest first.
%       eps_den      Minimum denominator threshold
%                    (default 1e-14).
%
% Output:
%       xhat         Extrapolated vector (n-by-1).
%
% Uses  component wise Aitken Delta^2 extrapolation:
%
%       xhat = x0 - (x1-x0).^2 ./ (x2-2*x1+x0)
%
% Components with a small denominator retain their x2 value.
%
% 
%

%% Default parameter

if nargin < 4 || isempty(eps_den)
    eps_den = 1e-14;
end



%% Input validation

if numel(x0) ~= numel(x1) || numel(x0) ~= numel(x2)
    error('x0, x1 and x2 must have the same length.');
end


% convert input to columns 

x0 = x0(:);
x1 = x1(:);
x2 = x2(:);



%% Aitken Delta^2 extrapolation

dx  = x1 - x0;  % first difference 
d2x = x2 - 2*x1 + x0; % gets unstable here 

xhat = x2;

% Extrapolate only where the denominator is sufficiently large
valid = abs(d2x) > eps_den;

xhat(valid) = x0(valid) - dx(valid).^2 ./ d2x(valid);

end
