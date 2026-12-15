
function [xhat, residual, iters, converged,matvecs,info] = mypagerank_aitken(A, d, v, c,f,tol,maxmv,eps_den)
%
% PageRank by the power method with periodic Aitken extrapolation.
%
% [x, residual, iters, converged, ] = ...
%       pagerank_aitken(A, d, v, c, f, tol, maxmv)
%
% Inputs
%       A       sparse link matrix
%       d       dangling-page indicator
%       v       teleportation vector (n-by-1, sum(v)=1)
%       c       damping parameter, 0 < c < 1
%       tol     stopping tolerance (default: 1e-12)
%       maxmv   maximum number of power iterations (default: 1e5)
%       esp_den Aitken denominator tolerance 
% Outputs
%       x          PageRank vector
%       residual   ||F(x_k)-x_k||_1 at each iteration
%       iters      number of power iterations
%       converged  true if tolerance was reached
%       matvecs 
%       info 
%
%
% PageRank iteration:
%       G = c*A*x + c*(d'*x)*e + (1-c)*v*sum(x)
%
% Aitken extrapolation is applied every f iterations.
% f = 0 disables extrapolation.
%


%% Defining parameters
 
if nargin < 5 || isempty(f),       f = 10;      end
if nargin < 6 || isempty(tol),     tol = 1e-12;  end
if nargin < 7 || isempty(maxmv),   maxmv = 1e5; end
if nargin < 8 || isempty(eps_den), eps_den = 1e-14; end

%% Validation
v = v(:);
d = d(:);
n = size(A,1);

if n == 0 || size(A,2) ~= n || numel(d) ~= n || numel(v) ~= n
    error('A, d and v must have compatible dimensions.');
end
if ~isscalar(c) || ~isfinite(c) || c <= 0 || c >= 1
    error('c must satisfy 0 < c < 1.');
end
if ~isscalar(tol) || ~isfinite(tol) || tol <= 0
    error('tol must be a positive finite scalar.');
end
if any(~isfinite(v)) || any(v < 0) || abs(sum(v)-1) > 1e-10
    error('v must be finite, nonnegative and sum to 1.');
end
if any(~isfinite(d)) || any(d < 0)
    error('d must contain finite nonnegative values.');
end
if f ~= 0 && (f < 3 || f ~= floor(f))
    error('Aitken frequency must be 0 or an integer >= 3.');
end
if maxmv < 2 || maxmv ~= floor(maxmv)
    error('maxmv must be an integer >= 2.');
end

%% Setup
G = @(x) c*(A*x) + c*(d'*x)*v + (1-c)*v*sum(x);

x   = v;                 % current iterate (x_0 = v)
x1  = [];                % previous iterate
x2  = [];                % iterate before that
Gx  = G(x);
matvecs   = 1;
iters     = 0;
converged = false;
res       = zeros(maxmv,1);
info = struct('attempted', 0, 'accepted', 0);

%% Main loop
while iters < maxmv
    r = norm(Gx - x, 1);          % residual of the current iterate
    iters = iters + 1;
    res(iters) = r;

    if r < tol
        converged = true;
        x = Gx;
        break;
    end

    if iters >= maxmv
        x = Gx;
        break;

    end 

    % ---- Aitken attempt on (x2, x1, x) ----
    if f > 0 && mod(iters, f) == 0 && ~isempty(x2)

        [xtry, ok] = aitken_step(x2, x1, x, eps_den);

        if ok
            info.attempted = info.attempted + 1;
            Gt = G(xtry);
            matvecs = matvecs + 1;
            rt = norm(Gt - xtry, 1);
            if rt < r                         % accept only if it helps
                info.accepted = info.accepted + 1;
                x  = xtry;
                Gx = Gt;
                x1 = [];  x2 = [];            % restart history
                res(iters) = rt;
                if rt < tol
                    converged = true;
                    x = Gt;
                    break;
                end
            end
        end
    end

    % ---- power step ----
    x2 = x1;
    x1 = x;
    x  = Gx;
    Gx = G(x);
    matvecs = matvecs + 1;
end

xhat     = x;
residual = res(1:iters);
end







