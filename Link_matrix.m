function [P] = Link_matrix(L,v)
%UNTITLED3 Summary of this function goes here
%   Detailed explanation goes here



tol = 1e-12;
n = size(L, 1); % building the link matrix 

% Checking the Graph 
if size(L,2) ~= n 

 error('L must be square.');

end


% Checking the teleportation vector 

if nargin < 2 || isempty(v)

    v = ones(n, 1) / n;

end
v = v(:);

% Checking the matrix L
if numel(v) ~= n

    error('v must have one entry per page')
end

if any (v < 0) 

    error('v must be non-negative')
end 

if abs(sum(v)- 1) > tol
    
    error('v must be a nonngeative n-vector with sum 1');    

end


%% Creating the Link matrix A and accounting for dangling nodes 


L    = spones(sparse(L));    % every link counts once
outdeg = full(sum(L, 1))';           % n-by-1 number of outlinks
d      = double(outdeg == 0);          % dangling indicator

inv = zeros(n, 1);
inv(outdeg > 0) = 1 ./ outdeg(outdeg > 0);
A = L * spdiags(inv, 0, n, n);       % scale column j by 1/outdeg(j)

% matrix-free product with the Google matrix 
e = ones(n, 1);
mul = @(x, c) c * (A * x) + (c / n) * (d' * x) * e + (1 - c) * v * sum(x);

P = struct('A', A, 'd', d, 'v', v, 'n', n, 'mul', mul);
end