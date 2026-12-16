%VALIDATE_FOUR_NODE  Four-node example: hand-constructed link matrix, Google
%   matrix, eigenvalues, PageRank from eig, and validation of Link_matrix and
%   pagerank_powermethod. 
%
%  

clear; clc;
c   = 0.85; % damping parameter 
tol = 1e-12; % tolerance 
maxmv = 1e5; %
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
fprintf('||G*x - x||_1 = %.2e\n', norm(G * xeig - xeig, 1));
[~, order] = sort(xeig, 'descend');
fprintf('Ranking (best first): %s\n', mat2str(order'));

%% ---- 3. link-matrix validation: Link_matrix versus the hand matrix --------------
% L(i,j) = 1 means page j links to page i
L = [0 0 1 1;
     1 0 0 0;
     1 1 0 1;
     1 1 0 0];
[A, d, v] = myLinkmatrix(L);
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

% independently evaluate fixed point residual 
G_fp = @(z) c*A*z + c*(d'*z)*v + (1-c)*v*sum(z);
final_fp_power = norm(G_fp(x)-x,1);


err1   = norm(x - xeig, 1);
errinf = norm(x - xeig, inf);
bound  = c * residual(end) / (1 - c);
rho    = abs(lamG(2));                          % predicted asymptotic factor

fprintf('\n--- power method (c = %.2f, tol = %.0e, start x0 = v) ---\n', c, tol);
fprintf('converged: %d\n', converged);
fprintf('iterations: %d\n', iters);
fprintf('matrix-vector products with A: %d (one per iteration)\n', iters);
fprintf('final residual: %.3e\n', residual(end));
fprintf('Independent final fixed-point residual: %.3e\n',final_fp_power);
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
fprintf('\nobserved factor (fit over last half): %.4f,  predicted |lambda_2(G)|: %.4f\n', exp(pfit(1)), rho);
fprintf('predicted iterations log(tol)/log(rho): %.1f,  observed: %d\n', log(tol) / log(rho), iters);
fprintf('guaranteed iterations ceil(log(2/tol)/log(1/c)): %d\n', ceil(log(2 / tol) / log(1 / c)));


% graphing the residual history 
fig_pm = figure; 
kp = (1:iters);

semilogy(kp,residual,'o--');
hold on;
yline(tol,'k--')







%% ---- 5. Aitken-accelerated Power Method validation ------------------------

f = 5;

[xhat, residual_aitken, iters_aitken, ...
    converged_aitken, matvecs_aitken,info_aitken] = ...
    mypagerank_aitken(A, d, v, c, f, tol, maxmv);

% Compare Aitken result against the eigenvector reference
final_residual_aitken = norm(G_fp(xhat)-xhat,1);
err1_aitken = norm(xhat - xeig, 1);
errinf_aitken = norm(xhat - xeig, inf);


% Check probability-vector properties

sum_error_aitken = abs(sum(xhat)-1);
min_entry_aitken = min(xhat);

% Display Aitken results

fprintf('\n--- Aitken-accelerated Power Method ---\n');
fprintf('Aitken frequency: %d\n', f);
fprintf('Converged: %d\n', converged_aitken);
fprintf('Iterations: %d\n', iters_aitken);
fprintf('Actual matrix-vector products with A: %d\n', matvecs_aitken);
fprintf('Extrapolations accepted / attempted: %d / %d\n',info_aitken.accepted, info_aitken.attempted);
fprintf('Final fixed-point residual: %.3e\n', final_residual_aitken);
fprintf('Error versus eig, 1-norm: %.3e\n', err1_aitken);
fprintf('Error versus eig, inf-norm: %.3e\n', errinf_aitken);
fprintf('Normalization error: %.3e\n', sum_error_aitken);
fprintf('Minimum PageRank entry: %.3e\n', min_entry_aitken);

% Display Aitken approximation versus eigenvector solution

disp('--- Aitken approximation versus eig ---');

disp(table((1:n)', xhat, xeig, abs(xhat-xeig), ...
    'VariableNames', {'page', 'aitken', 'eig', 'absdiff'}));

% Display Aitken residual history

disp('--- Aitken residual history (selected iterations) ---');

fprintf('%4s %12s %10s\n', 'k', 'r_k', 'r_k/r_(k-1)');

for k = [1 2 3 4 5 10 15 20 25 30 35 iters_aitken]

    if k <= iters_aitken

        if k == 1
            fprintf('%4d %12.3e %10s\n', ...
                k, residual_aitken(k), '---');
        else
            fprintf('%4d %12.3e %10.3f\n', ...
                k, residual_aitken(k), ...
                residual_aitken(k)/residual_aitken(k-1));
        end

    end
end

% Graphing residual independently 

fig_aitken = figure;
k_aitken = (1:iters_aitken);
semilogy(k_aitken,residual_aitken,'s--')
hold on;
xline(f:f:iters_aitken,':'); yline(tol,'k--')

%% 6. Residual-history plot (same fixed-point residual definition)
% Histories must both be ||G(x_k)-x_k||_1 for a fair plot.
figpm_aitken = figure;
semilogy(1:numel(residual),residual,'b-o','LineWidth',1.5,'MarkerSize',4);
hold on;
semilogy(1:numel(residual_aitken),residual_aitken,'r-s','LineWidth',0.5,'MarkerSize',2);
yline(tol,'k--','Tolerance','HandleVisibility','on');
grid on;
xlabel('Iteration');
ylabel('Fixed-point residual  ||G(x_k)-x_k||_1');
title(sprintf('Four-node PageRank: Power vs Aitken (c = %.2f, f = %d)',c,f));
legend('Power method','Aitken method','Tolerance','Location','best');
hold off;

exportgraphics(figpm_aitken,'results/FOUR NODE: PowerMethod vs Aitken Extrapolation.PNG')


