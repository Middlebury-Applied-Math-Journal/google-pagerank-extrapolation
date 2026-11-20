
% Section 5: larger-graph experiments.  Compares the plain power method
% (f = 0) with Aitken extrapolation at several frequencies, for several
% damping parameters c.  (The four-node validation lives in validate_four_node.m.)
%
% Requires: Link_matrix.m, pagerank_aitken.m
clear; clc; rng(1);                            % clean workspace; fixed seed so the graph is reproducible
 
if ~exist('results','dir'), mkdir('results'); end   % output folder for the table and figures
 
%% ---------------- Build the larger graph ----------------
% Community-structured web graph: nb blocks of pages, most links stay inside
% the block, so |lambda_2(A-tilde)| is close to 1 (as in real web graphs).
n        = 5000;                               % number of pages
nb       = 25;                                 % number of communities
bs       = n / nb;                             % pages per community
pin      = 0.995;                              % probability a link stays inside its community
avgdeg   = 8;                                  % target average out-degree
dangfrac = 0.05;                               % fraction of pages with no outlinks (dangling)
 
rows = cell(n,1);                              % rows{j} = targets of page j (preallocated cell array)
cols = cell(n,1);                              % cols{j} = copies of j, one per outlink
for j = 1:n                                    % loop over source pages
    if rand < dangfrac, continue; end          % with probability dangfrac, page j is dangling
    k = 1 + floor(-avgdeg*log(rand));          % out-degree: 1 + exponential(avgdeg)
    k = min(k, 60);                            % cap the out-degree
    b = floor((j-1)/bs);                       % community of page j (0-based)
    t = zeros(k,1);                            % link targets of page j
    for q = 1:k
        if rand < pin                          % intra-community link, skewed toward community hubs
            t(q) = b*bs + max(1, ceil(bs * rand^2.5));
        else                                   % inter-community link, skewed toward global hubs
            t(q) = max(1, ceil(n * rand^2.5));
        end
    end
    t = unique(t);                             % duplicate links count once
    t(t == j) = [];                            % remove self-links
    rows{j} = t(:);                            % store targets of page j
    cols{j} = j * ones(numel(t),1);            % store the source index for each link
end
L = sparse(vertcat(rows{:}), vertcat(cols{:}), 1, n, n);   % adjacency matrix: L(i,j) = 1 if j links to i
[A, d, v] = Link_matrix(L);                    % link matrix, dangling indicator, uniform teleportation
fprintf('Graph: n = %d, nnz = %d, dangling pages = %d\n', n, nnz(A), sum(d));   % basic graph statistics
 
% Leading eigenvalue moduli of A-tilde = A + v d' (matrix-free); |lambda_2| sets the rate rho = c|lambda_2|
Atilde = @(x) A*x + v*(d'*x);                  % corrected link matrix applied to a vector
lam    = eigs(Atilde, n, 6, 'lm');             % six largest-modulus eigenvalues
lam    = sort(abs(lam), 'descend');            % moduli, largest first (lam(1) = 1)
fprintf('|lambda_2(A-tilde)| = %.4f, |lambda_3| = %.4f\n\n', lam(2), lam(3));


%% ASYMPTOTIC CONVERGENCE FACTOR


% Estimate the eigenvalues with largest magnitude.
% We need the two largest eigenvalue magnitudes.
opts.tol = 1e-10;
opts.maxit = 2000;

lambda_Atilde = eigs(Atilde, n, 6, 'largestabs', opts);

% Sort eigenvalues by magnitude, largest first.
[~,idx] = sort(abs(lambda_Atilde), 'descend');
lambda_Atilde = lambda_Atilde(idx);

% The second-largest eigenvalue magnitude
lambda2_Atilde = abs(lambda_Atilde(2));

% Calculate convergence factor for each damping parameter.
rho_values = zeros(length(cs),1);

fprintf('\nASYMPTOTIC CONVERGENCE FACTORS\n');
fprintf('---------------------------------------\n');
fprintf('   c       |lambda_2(G)|\n');
fprintf('---------------------------------------\n');

for j = 1:length(cs)

    c = cs(j);

    % Theoretical asymptotic convergence factor
    rho_values(j) = c * lambda2_Atilde;

    fprintf('  %.2f       %.8f\n', c, rho_values(j));

end

fprintf('---------------------------------------\n');



 
%% ---------------- Experiment settings (identical for every run) ----------------
cs      = [0.50 0.85 0.95 0.99];               % damping parameters under study
freqs   = [-1 0 5 10 20 50];                   % -1 = pagerank_powermethod, 0 = plain power method via pagerank_aitken, >0 = Aitken frequency
tol     = 1e-10;                               % stopping tolerance on ||G(x)-x||_1
maxmv   = 1e5;                                 % maximum number of power iterations
nrep    = 7;                                   % timing repetitions; the median is reported
% starting vector is x0 = v inside pagerank_aitken, so it is the same for every run
 
pagerank_aitken(A, d, v, 0.85, 0, tol, maxmv);   % warm-up call so the first timed run is not penalized
pagerank_powermethod(A, d, v, 0.85,tol,maxmv); % warm-up for the standalone power method
 
labels = arrayfun(@(f) sprintf('f = %d', f), freqs, 'UniformOutput', false);   % legend labels
labels(freqs < 0)  = {'pagerank\_powermethod'};                               % f = -1
labels(freqs == 0) = {'power (f = 0)'};                                       % f = 0
 
%% ---------------- Run all experiments ----------------
results = zeros(numel(cs)*numel(freqs), 10);   % preallocate: one row per (c, f) pair
hist    = cell(numel(cs), numel(freqs));       % residual histories for plotting
row = 0; % row counter

for ic = 1:numel(cs)                           % loop over damping parameters
    c = cs(ic);
    [xref,residual_ref,~,converged_ref] = pagerank_aitken(A, d, v, c, 0, 1e-13, maxmv);   % high-accuracy reference (plain power, tight tol)
    for jf = 1:numel(freqs)                    % loop over Aitken frequencies
        f = freqs(jf);
        if f < 0                               % standalone pagerank_powermethod (step-difference residual)
            runit = @() pagerank_powermethod(A, d, v, c,tol,maxmv);
            [x, r, it, conv] = runit();        % run once for the statistics
            mv   = it;                         % one matvec per iteration in this routine
            inf_ = struct('attempted', 0, 'accepted', 0);   % no extrapolation
        else                                   % pagerank_aitken (f = 0 is the plain method)
            runit = @() pagerank_aitken(A, d, v, c, f, tol, maxmv);
            [x, r, it, conv, mv, inf_] = runit();           % run once for the statistics
        end

        t = zeros(nrep,1);                     % storage for timing repetitions
        for k = 1:nrep                         % repeat the timing experiment
            tic;                               % start the timer
            runit();                           % identical run being timed
            t(k) = toc;                        % elapsed seconds
        end
        row = row + 1;                         % next table row
        results(row,:) = [c, f, it, mv, r(end), norm(x - xref, 1), ...   % damping, frequency, iterations, matvecs,
                          median(t), inf_.attempted, inf_.accepted, conv]; % final residual, error, median time, Aitken stats, converged
        hist{ic, jf} = r;                      % keep the residual history
    end
end

 %% ---------------- Results table (all runs) ----------------
T = array2table(results, 'VariableNames', ...  % label the columns
    {'c','f','iters','matvecs','final_res','err_vs_ref','median_time_s', ...
     'attempted','accepted','converged'});
disp(T);                                       % print the full table
writetable(T, 'results/pagerank_results.csv'); % save it for the report

%% ---------------- Comparison: pagerank_powermethod vs pagerank_aitken ----------------
% For every c: the power method against the BEST Aitken frequency (fewest matvecs among converged runs).
nc  = numel(cs);
cmp = zeros(nc, 11);                           % one row per c
bestf = zeros(nc,1);                          % best Aitken frequency for each c

for ic = 1:nc
    c = cs(ic);
    P = T(T.c == c & T.f == -1, :);            % pagerank_powermethod row
    Q = T(T.c == c & T.f > 0 & T.converged == 1, :);   % converged Aitken rows
    if isempty(P)
        warning('Standalone power-method row missing for c=%.2f.',c);
        continue;
    end
    if isempty(Q)
        warning('No converged Aitken frequency for c=%.2f.',c);
        continue;
    end

    [~, ib] = min(Q.matvecs);                  % Aitken run with the fewest matvecs
    B = Q(ib, :);
    bestf(ic) = B.f;
    cmp(ic,:) = [c, P.iters, P.matvecs, P.median_time_s, ...      % power method: iterations, matvecs, time
                 B.f, B.iters, B.matvecs, B.median_time_s, ...    % best Aitken: f, iterations, matvecs, time
                 100*(1 - B.matvecs/P.matvecs), ...               % matvec saving in percent (< 0: Aitken costs more)
                 P.median_time_s/B.median_time_s, ...             % time speedup (> 1: Aitken faster)
                 100*B.accepted/max(B.attempted,1)];              % % of attempted extrapolations accepted
end
Tcmp = array2table(cmp, 'VariableNames', ...
    {'c','pm_iters','pm_matvecs','pm_time_s','best_f','ait_iters','ait_matvecs','ait_time_s', ...
     'matvec_saving_pct','time_speedup','accept_pct'});
fprintf('\n--- pagerank_powermethod vs best pagerank_aitken ---\n');
disp(Tcmp);                                    % side-by-side comparison per c
writetable(Tcmp, 'results/comparison_pm_vs_aitken.csv');

fprintf('\nMatvec ratio (method / pagerank_powermethod):\n');   % every method relative to the power method
for c = cs
    base = T.matvecs(T.c == c & T.f == -1);    % matvecs of pagerank_powermethod at this c
    for f = freqs(freqs >= 0)
        mv = T.matvecs(T.c == c & T.f == f);   % f = 0: same method through pagerank_aitken; f > 0: Aitken
        fprintf('c = %.2f, f = %2d : %.3f\n', c, f, mv/base);   % < 1 means fewer matvecs than the power method
    end
end

 
%% ---------------- Figure 1: residual histories, one panel per c ----------------
fig1 = figure('Position', [100 100 900 700]);  % large window for a 2-by-2 grid
cols_f = lines(numel(freqs));                  % one color per curve
for ic = 1:numel(cs)
    subplot(2,2,ic); hold on;                  % one panel per damping parameter
    for jf = 1:numel(freqs)
        r = hist{ic, jf};                      % residual history for this (c, f)
        if freqs(jf) < 0                       % pagerank_powermethod: thick black solid
            sty = {'k-', 'LineWidth', 2.2};
        elseif freqs(jf) == 0                  % plain power method via pagerank_aitken: magenta dashed
            sty = {'m--', 'LineWidth', 1.4};
        else                                   % Aitken: colored solid
            sty = {'-', 'Color', cols_f(jf,:), 'LineWidth', 1.2};
        end
        plot(1:numel(r), r, sty{:}, 'DisplayName', labels{jf});
    end
    set(gca, 'YScale', 'log'); grid on;        % log scale, grid
    yline(tol, 'r-.', 'HandleVisibility', 'off');   % tolerance line
    xlabel('iteration'); ylabel('||G(x_k)-x_k||_1');
    title(sprintf('c = %.2f', cs(ic)));
    legend('Location', 'northeast', 'FontSize', 7);   % legend in every panel
end
print(fig1, 'results/residuals_by_c', '-dpdf'); % save the figure


