
function [xhat, residual, iters, converged] = pagerank_aitken(A, d, v, c)
%
% PageRank by the power method with periodic Aitken extrapolation.
%
% [x, residual, iters, converged, nextrap, nmatvec] = ...
%       pagerank_aitken(A, d, v, c, f, tol, maxmv)
%
% Inputs
%       A       sparse link matrix
%       d       dangling-page indicator
%       v       teleportation vector (n-by-1, sum(v)=1)
%       c       damping parameter, 0 < c < 1
%       tol     stopping tolerance (default: 1e-8)
%       maxmv   maximum number of power iterations (default: 1e5)
%       esp_den Aitken denominator tolerance 
%
% Outputs
%       x          PageRank vector
%       residual   ||F(x_k)-x_k||_1 at each iteration
%       iters      number of power iterations
%       converged  true if tolerance was reached
%
% PageRank iteration:
%       F(x) = c*A*x + (c/n)*(d'*x)*e + (1-c)*v*sum(x)
%
% Aitken extrapolation is applied every f iterations.
% f = 0 disables extrapolation.
%

%% Defining parameters

tol = 1e-12;   %if nargin < 5 || isempty(tol),  
maxmv = 1e5; %if nargin < 6 || isempty(maxmv),  
%esp_den = 1e-14; %if nargin < 7 || isempty(esp_den), 

%% Input validation

if ~isscalar(c) || ~isfinite(c) || c <= 0 || c >= 1
    error('c must satisfy 0 < c < 1.');
end


if ~isscalar(tol) || ~isfinite(tol) || tol <= 0
    error('tol must be a positive finite scalar.');
end

if ~isscalar(maxmv) || ~isfinite(maxmv) || ...
        maxmv < 1 || maxmv ~= floor(maxmv)
    error('maxmv must be a positive integer.');
end


% Initializing 

v = v(:);
d = d(:);
n = length(v); % getting the number of pages 

if n == 0 || numel(d) ~= n || ...
        size(A,1) ~= n || size(A,2) ~= n
    error('A, d and v must have compatible dimensions.');
end

if any(~isfinite(v)) || any(v < 0) || ...
        abs(sum(v)-1) > 1e-12
    error('v must be finite, nonnegative and sum to 1.');
end

if any(~isfinite(d)) || any(d < 0)
    error('d must contain finite nonnegative values.');
end

e = ones(n,1); % creating the vector of ones 



% Constructing the Google matrix 
A_tilde = A + v*d' ;

G = c*A_tilde + (1-c)*v*e' ;


% Initialization of the step vectors

x0 = v;

x1 = G*x0 ;

x2 = G*x1 ;

% Initializing Outputs 

xhat = x2;
residual = inf;
iters = 2;
converged = false;

%% Apply Aitken Technique 

while iters < maxmv


    xhat = aitken_step(x0,x1,x2,1e-14) ; % applying the Accleration using 3 iterates 

    residual = norm(G*xhat - xhat,1); % calculating the fixed-point residual 

    % Checking convergence 

    if residual < maxmv
        converged = true;
        break;
    end


    % advance the power method 

    x0 = x1;
    x1 = x2;
    x2= G*x1;


    % get the new iteration 

   iters = iters + 1;

end






