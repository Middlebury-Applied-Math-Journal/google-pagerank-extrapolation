function [x, residual, iters, converged, err, drift] = mypagerank_powermethod(A,d,v,c,tol,maxmv,xref)
%
%
%   [x, residual, iters, converged, err, drift] = pagerank_powermethod(A,d,v,c)
%
%
%
%
%   Inputs
%       A   sparse link matrix from Link_matrix
%       d   dangling-page indicator from Link_matrix
%       v   teleportation vector (n-by-1, v >= 0, sum(v) = 1); also the start
%       c   damping parameter, 0 < c < 1
%       tol     convergence tolerance on ||x_k - x_{k-1}||_1 (default 1e-12)
%       maxmv   maximum number of iterations/matvecs (default 1e5)
%       xref    optional reference vector for the error history (default [])
%
%   Outputs
%       x          PageRank vector (n-by-1, sum(x) = 1)
%       residual   ||x_k - x_{k-1}||_1 at each iteration
%       iters      number of iterations (= number of matvecs)
%       converged  true if the tolerance was reached
%       err        error against a reference at each iteration ([] if no
%                  reference is set)
%       drift      |sum(x_k) - 1| at each iteration
%
%   Each iteration computes
%       x_k = c*A*x + c*(d'*x)*v + (1-c)*v*(e' * x),   e = ones(n,1).
%

if nargin < 5 || isempty(tol),   tol = 1e-12;  end    % convergence tolerance
if nargin < 6 || isempty(maxmv), maxmv = 1e5;  end    % maximum number of iterations
if nargin < 7,                   xref = [];    end    % reference vector

%% Check the dimensions of A

if ~ismatrix(A) || size(A,1) ~= size(A,2) || isempty(A)
    error('A must be a nonempty square matrix.');
end

n = size(A,1);     % number of webpages

if ~isreal(A) || any(~isfinite(nonzeros(A))) || any(nonzeros(A) < 0)
    error('A must contain finite, nonnegative real entries.');
end

% Prepare and validate the teleportation vector v

v = v(:);

if numel(v) ~= n
    error('v must have one entry per page.');
end

if ~isreal(v) || any(~isfinite(v)) || any(v < 0)
    error('v must contain finite, nonnegative probabilities.');
end

if abs(sum(v) - 1) > tol
    error('The entries of v must sum to one.');
end

% Prepare and validate the dangling-node vector d

d = d(:);

if numel(d) ~= n
    error('d must have one entry per page.');
end

if ~isreal(d) || any(~isfinite(d)) || any(d ~= 0 & d ~= 1)
    error('d must contain only zeros and ones.');
end

% Check the column sums of A

colsum = full(sum(A,1))';

if any(abs(colsum - (1-d)) > tol)
    error('Columns of A must sum to 1 for non-dangling pages and 0 for dangling pages.');
end

% Validate the damping parameter c

if ~isscalar(c) || ~isreal(c) || ~isfinite(c) || c <= 0 || c >= 1
    error('c must be a finite scalar satisfying 0 < c < 1.');
end

% Validate the optional reference vector

useref = ~isempty(xref);

if useref
    xref = xref(:);

    if numel(xref) ~= n || ~isreal(xref) || any(~isfinite(xref))
        error('xref must contain n finite real entries.');
    end
end

% Build the vector of ones

e = ones(n,1);

%% Initialize the PageRank vector

x = v;             % initial PageRank vector: x_0 = v

% Allocate memory for iteration results

residual = zeros(maxmv,1);
drift = zeros(maxmv,1);
err = zeros(maxmv,1);

converged = false;

%% Start the Power Method

k = 0;

while k < maxmv

    k = k + 1;


    % Calculate the new PageRank vector
    xn = c * (A * x) + c * (d' * x) * v + (1-c) * v * (e' * x);

    % Calculate the difference between consecutive iterations
    r = norm(xn - x, 1);

    residual(k) = r;

    % Measure the deviation from total probability equal to one
    drift(k) = abs(sum(xn) - 1);

    % Calculate error if a reference vector is provided
    if useref
        err(k) = norm(xn - xref, 1);
    end

    % Update the PageRank vector
    x = xn;

    % Check the convergence condition
    if r < tol
        converged = true;
        break;
    end

end

%% Check whether convergence was achieved

if ~converged
    error('No convergence. Try increasing maxmv.');
end

%% Store the final results

iters = k;

residual = residual(1:k);
drift = drift(1:k);

if useref
    err = err(1:k);
else
    err = [];
end

end


