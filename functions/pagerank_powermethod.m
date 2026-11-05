function [x, residual, iters, converged, err, drift] = pagerank_powermethod(A,d,v,c)
%
%   [x, residual, iters, converged, err, drift] = pagerank_powermethod(A,d,v,c)
%
%   Summary: 
%
%
%
%
%   Input:
%
%
%
%
%
%   Output:
%
%
%
%
%
%
%
%
%

tol = 1e-12;
maxmv = 1e5;
xref = [];

if c <= 0 || c >= 1 
    error('c must satisfy 0 < c < 1');
end 

%Build vectors 
v = v(:);
d = d(:);
n = numel(v);
e = ones(n,1);
useref = ~isempty(xref);


x = v;

residual = zeros(maxmv,1);
drift = zeros(maxmv,1);
err = zeros(maxmv,1);

converged = false;
k = 0;

while k < maxmv
    k = k +1;
    xn = c * (A * x) +(c / n) *(d' * x) * e + (1-c) * v * sum(x) ;
    r = norm(xn - x, 1);

    residual(k) = r;
    drift(k) = abs(sum(xn) - 1);

    if useref, err(k) = norm(xn - xref(:), 1);
    
    end

    x = xn;

    if r < tol
        converged = true;
        break

    end
end




if ~converged
    error('No convergence, try bigger maxmv');
end



iters = k;
residual   = residual(1:k);
drift = drift(1:k);

if useref
    err = err(1:k);
else
    err = [];
end



