%VALIDATE_FOUR_NODE  Four-node example: hand-constructed link matrix, Google
%   matrix, eigenvalues, PageRank from eig, and validation of Link_matrix and
%   pagerank_powermethod. 
%
%  

clear; clc;
c   = 0.85; % damping parameter 
tol = 1e-12; % tolerance 
n   = 4; % number of webpages 
e   = ones(n, 1); % all ones vector 


%% ---- 1. hand-constructed matrices -----------------------------------------
% Link matrix by hand 
A_hand = [0   0   1  1/2;
          1/3 0   0  0;
          1/3 1/2 0  1/2;
          1/3 1/2 0  0];
v_hand = e / n;                                % uniform teleportation
G = c * A_hand + (1 - c) * v_hand * e';        % no dangling pages, so A-tilde = A

disp('--- hand-constructed link matrix A ---');
disp(A_hand);
fprintf('Column sums of A: %s\n', mat2str(sum(A_hand, 1), 6));
disp('--- Google matrix G for c = 0.85 ---');
disp(G);
fprintf('Column sums of G: %s\n', mat2str(sum(G, 1), 16));
fprintf('All entries of G positive: %d\n', all(G(:) > 0));

%% ---- 2. eigenvalues and the PageRank vector from eig ---------------------------
lamA = eig(A_hand);
[~, ia] = sort(abs(lamA), 'descend');
lamA = lamA(ia);
[V, D] = eig(G);
lamG = diag(D);
[~, im] = sort(abs(lamG), 'descend');
lamG = lamG(im);

disp('--- eigenvalues of A and of G  ---');
fprintf('%-4s %22s %10s | %22s %10s\n', '', 'eig(A)', '|.|', 'eig(G)', '|.|');
for j = 1:n
    fprintf('%-4d %9.4f %+9.4fi %10.4f | %9.4f %+9.4fi %10.4f\n', j, ...
        real(lamA(j)), imag(lamA(j)), abs(lamA(j)), ...
        real(lamG(j)), imag(lamG(j)), abs(lamG(j)));
end
fprintf('max | lambda_j(G - c*lambda_j(A) | for j >= 2: %.2e\n', ...
    max(abs(lamG(2:n) - c * lamA(2:n))));

[~, i1] = min(abs(diag(D) - 1));               % eigenvalue closest to 1
xeig = real(V(:, i1));
xeig = xeig / sum(xeig);                       % normalize to sum 1
fprintf('\nPageRank vector from eig: %s\n', mat2str(xeig', 6));
fprintf('||M*x - x||_1 = %.2e\n', norm(G * xeig - xeig, 1));
[~, order] = sort(xeig, 'descend');
fprintf('Ranking (best first): %s\n', mat2str(order'));

%% ---- 3. link-matrix validation: Link_matrix versus the hand matrix --------------
% L(i,j) = 1 means page j links to page i
L = [0 0 1 1;
R     1 0 0 0;
     1 1 0 1;
     1 1 0 0];
[A, d, v] = Link_matrix(L);
A_code = full(A);
diffA  = abs(A_code - A_hand);

disp('--- Link_matrix output ---');
disp(A_code);
disp('--- |A_code - A_hand| entry by entry ---');
disp(diffA);
fprintf('max entrywise difference = %.2e\n', max(diffA(:)));
fprintf('d'' = %s,  v'' = %s\n', mat2str(d', 4), mat2str(v', 4));
if max(diffA(:)) < 1e-15 && all(d == 0) && norm(v - v_hand, inf) < 1e-15
    disp('PASS: Link_matrix matches the hand-constructed matrix.');
else
    disp('FAIL: Link_matrix differs from the hand-constructed matrix.');
end

%% ---- 4. power-method validation ----------------------------------------------------
[x, residual, iters, converged, ~, drift] = pagerank_powermethod(A, d, v, c);

err1   = norm(x - xeig, 1);
errinf = norm(x - xeig, inf);
bound  = c * residual(end) / (1 - c);
rho    = abs(lamG(2));                          % predicted asymptotic factor

fprintf('\n--- power method (c = %.2f, tol = %.0e, start x0 = v) ---\n', c, tol);
fprintf('converged: %d\n', converged);
fprintf('iterations: %d\n', iters);
fprintf('matrix-vector products with A: %d (one per iteration)\n', iters);
fprintf('final residual: %.3e\n', residual(end));
fprintf('error vs eig, 1-norm: %.3e,  inf-norm: %.3e\n', err1, errinf);
fprintf('guaranteed bound c*r/(1-c): %.3e  (error <= bound: %d)\n', bound, err1 <= bound);
%fprintf('loss of normalization |sum(x)-1|: %.2e\n', drift(end));

disp('--- approximation versus eig ---');
disp(table((1:n)', x, xeig, abs(x - xeig), ...
    'VariableNames', {'page', 'power', 'eig', 'absdiff'}));

disp('--- residual history (selected iterations) ---');
fprintf('%4s %12s %10s\n', 'k', 'r_k', 'r_k/r_(k-1)');
for k = [1 2 3 4 5 10 15 20 25 30 35 iters]
    if k <= iters
        if k == 1
            fprintf('%4d %12.3e %10s\n', k, residual(k), '---');
        else
            fprintf('%4d %12.3e %10.3f\n', k, residual(k), residual(k) / residual(k-1));
        end
    end
end

% asymptotic factor: fit log(residual) over the second half of the run
kk = (ceil(iters/2):iters)';
pfit = polyfit(kk, log(residual(kk)), 1);
fprintf('\nobserved factor (fit over last half): %.4f,  predicted |lambda_2(M)|: %.4f\n', exp(pfit(1)), rho);
fprintf('predicted iterations log(tol)/log(rho): %.1f,  observed: %d\n', log(tol) / log(rho), iters);
fprintf('guaranteed iterations ceil(log(2/tol)/log(1/c)): %d\n', ceil(log(2 / tol) / log(1 / c)));


%% ---- figure: residual history ----------------------------------------------------------
ks  = (1:iters)';
Cenv = max(residual ./ rho .^ ks);               % smallest C with r_k <= C*rho^k
fig = figure;
semilogy(ks, residual, 'o-', 'LineWidth', 1.2);
hold on;
semilogy(ks, Cenv * rho .^ ks, 'k--');
semilogy(ks, residual(1) * c .^ (ks - 1), ':', 'Color', [0.5 0.5 0.5], 'LineWidth', 1.2);
semilogy([1 iters], [tol tol], 'r-.');
hold off;
xlabel('iteration k (= matrix-vector products)');
ylabel('residual');
legend('residual r_k', sprintf('envelope C|\\lambda_2|^k, |\\lambda_2| = %.4f', rho), ...
    'c^{k-1} r_1 (guaranteed rate)', 'tol', 'Location', 'northeast');
grid on;

if ~exist('figures', 'dir'), mkdir('figures'); end
print(fig, 'results/four_node_residuals', '-dpdf');