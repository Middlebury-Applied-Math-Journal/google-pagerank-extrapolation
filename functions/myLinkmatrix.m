function [A,d,v] = Link_matrix(L,v)
%
%
%   [A, d, v] = Link_matrix(L, v)
%
%   Converts the adjacency matrix of a directed web graph into the sparse
%   link matrix A used by the power method, and checks the teleportation
%   vector v.
%
%   Inputs
%       L   n-by-n adjacency matrix (sparse  or full). L(i,j) ~= 0 means page j
%           links TO page i, so column j lists the outlinks of page j.
%           Duplicate links and link weights are ignored (each link counts once).
%       v   teleportation vector, n entries, v >= 0, sum(v) = 1.
%           If omitted or empty, the uniform vector ones(n,1)/n is used.
%
%   Outputs
%       A   n-by-n sparse link matrix: A(i,j) = 1/outdeg(j) if page j links to
%           page i, and 0 otherwise. Every column of a page with outlinks sums
%           to 1; the column of a dangling page is all zeros.
%       d   n-by-1 dangling indicator: d(j) = 1 if page j has no outlinks,
%           and 0 otherwise.
%       v   n-by-1 teleportation vector (the default if none was given).
%
% 
%

checktol = 1e-12;
n = size(L, 1); % number of pages in the graph 

% Checking the Graph 
if size(L,2) ~= n 

 error('L must be square.');

end


% Checking the teleportation vector 

if nargin < 2 || isempty(v)

    v = ones(n, 1) / n;

end
v = v(:);

% Checking that the teleportation probability exist for every page 
if numel(v) ~= n
    error('v must have one entry per page')
end

% Probabilities are non negative 
if any(~isfinite(v)) || any (v < 0) 
    error('v must be non-negative')
end 

%Total Probability = 1 
if abs(sum(v)- 1) > checktol
    error('v must be a nonngeative n-vector with sum 1');    
end


%% Creating the Link matrix  

L    = spones(sparse(L));    % every link counts once
outdeg = full(sum(L, 1))';           % n-by-1 number of outlinks
d      = double(outdeg == 0);          % dangling indicator

invdeg = zeros(n, 1);
invdeg(outdeg > 0) = 1 ./ outdeg(outdeg > 0);
A = L * spdiags(invdeg, 0, n, n);       % scale column j by 1/outdeg(j)

end