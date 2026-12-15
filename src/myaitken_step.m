
function [xhat,ok]= myaitken_step(x2, x1, x0,eps_den)
%
% Aitken extrapolation of three consecutive power iterates.
%
%   xhat = aitken_step(x1, x1, x0, eps_den)
%
% Inputs:
%       x2, x1, x0   Three consecutive iterates, oldest first.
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



%% Input validation

if numel(x0) ~= numel(x1) || numel(x0) ~= numel(x2)
    error('x0, x1 and x2 must have the same length.');
end

if nargin < 4 || isempty(eps_den), eps_den = 1e-14; end

% initializing vectors 
x2 = x2(:); x1 = x1(:); x0 = x0(:);


xhat = x0;
ok = false;

g1  = x1 - x2;
g2  = x0 - x1;
h   = g2 - g1; % this is the second difference 
den = g1' * h;


if ~isfinite(den) || abs(den) <= eps_den
    return;
end

xhat = x2 - ((g1' * g1) / den) * g1;

if any(~isfinite(xhat))
    xhat = x0;
    return;
end

xhat = max(xhat, 0);
s = sum(xhat);

if s <= 0
    xhat = x0;
    return;

end
xhat = xhat / s;
ok = true;
end


