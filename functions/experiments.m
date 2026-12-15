
% Section 5: larger-graph experiments.  Compares the plain power method
% (f = 0) with Aitken extrapolation at several frequencies, for several
% damping parameters c.  
%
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

ConvergenceTable = table(cs(:), rho_values, ...
    'VariableNames', {'Damping_Parameter_c', 'Convergence_Factor '});

writetable(ConvergenceTable, 'Asymptotic_Convergence_Factors.csv');

%% ---- convergence-factor table as a printable PDF -------------------------
darkPurple = [0.33 0.17 0.41];
gridColor  = [0.80 0.80 0.80];

nc   = numel(cs);
colw = [1.2 2.2];                              % relative column widths
x0   = [0 cumsum(colw)];
W    = sum(colw);
H    = nc + 1;                                 % header row + one row per c

figC = figure('Color', 'w', 'Position', [100 100 420 55*H + 70]);
axC  = axes(figC, 'Position', [0.04 0.16 0.92 0.80]);
hold(axC, 'on');
set(axC, 'XLim', [0 W], 'YLim', [0 H], 'YDir', 'reverse');
axis(axC, 'off');

headers = {'c', 'Convergence factor \rho = c|\lambda_2(Ã)|'};
headers{2} = 'Convergence factor';             % short header; define rho in the caption
for j = 1:2                                    % header row
    rectangle(axC, 'Position', [x0(j) 0 colw(j) 1], ...
        'FaceColor', darkPurple, 'EdgeColor', gridColor);
    text(axC, x0(j) + 0.12, 0.5, headers{j}, 'Color', 'w', 'FontWeight', 'bold', ...
        'FontSize', 12, 'VerticalAlignment', 'middle');
end

for i = 1:nc                                   % one row per damping parameter
    entries = {sprintf('%.2f', cs(i)), sprintf('%.4f', rho_values(i))};
    for j = 1:2
        rectangle(axC, 'Position', [x0(j) i colw(j) 1], ...
            'FaceColor', 'w', 'EdgeColor', gridColor);
        text(axC, x0(j) + 0.12, i + 0.5, entries{j}, 'FontSize', 12, ...
            'VerticalAlignment', 'middle');
    end
end

note = sprintf('|\\lambda_2(Ã)| = %.4f', lambda2_Atilde);
note = sprintf('Computed as c times |lambda_2| of the corrected link matrix, with |lambda_2| = %.4f.', ...
    lambda2_Atilde);
text(axC, 0, H + 0.45, note, 'FontSize', 9, 'Color', [0.35 0.35 0.40], ...
    'VerticalAlignment', 'top', 'Clipping', 'off');

exportgraphics(figC, 'Asymptotic_Convergence_Factors.pdf', 'ContentType', 'vector');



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
%% ---------------- The comparison table as a printable PDF ----------------
function drawHeaderCell(ax, x, y, w, h, s, faceColor, edgeColor)
rectangle(ax, 'Position', [x y w h], 'FaceColor', faceColor, 'EdgeColor', edgeColor);
text(ax, x + w/2, y + h/2, s, 'Color', 'w', 'FontWeight', 'bold', ...
    'FontSize', 11, 'HorizontalAlignment', 'center', 'VerticalAlignment', 'middle');
end
darkPurple = [0.33 0.17 0.41];
gridColor  = [0.80 0.80 0.80];
colw = [0.9 1.1 1.2 0.8 1.1 1.2 1.1];          % relative column widths
x0   = [0 cumsum(colw)];
W    = sum(colw);
H    = nc + 2;                                 % two header rows + one row per c

figP = figure('Color', 'w', 'Position', [100 100 780 52*H + 80]);
axP  = axes(figP, 'Position', [0.03 0.15 0.94 0.82]);
hold(axP, 'on');
set(axP, 'XLim', [0 W], 'YLim', [0 H], 'YDir', 'reverse');
axis(axP, 'off');


hdr = @(x, y, w, h, s) drawHeaderCell(axP, x, y, w, h, s, darkPurple, gridColor);

hdr(x0(1), 0, colw(1), 2, 'c');                                 % spans both header rows
hdr(x0(2), 0, colw(2) + colw(3), 1, 'Power method');            % group label
hdr(x0(4), 0, colw(4) + colw(5) + colw(6), 1, 'Best Aitken');   % group label
hdr(x0(7), 0, colw(7), 2, 'Saved');                             % spans both header rows
sub = {'Iterations', 'Products', 'f', 'Iterations', 'Products'};
for j = 1:5
    hdr(x0(j + 1), 1, colw(j + 1), 1, sub{j});
end

for i = 1:nc                                    % one row per damping parameter
    entries = {sprintf('%.2f',  Tcmp.c(i)), ...
               sprintf('%d',    Tcmp.pm_iters(i)), ...
               sprintf('%d',    Tcmp.pm_matvecs(i)), ...
               sprintf('%d',    Tcmp.best_f(i)), ...
               sprintf('%d',    Tcmp.ait_iters(i)), ...
               sprintf('%d',    Tcmp.ait_matvecs(i)), ...
               sprintf('%.1f%%', Tcmp.matvec_saving_pct(i))};
    for j = 1:7
        rectangle(axP, 'Position', [x0(j) i + 1 colw(j) 1], ...
            'FaceColor', 'w', 'EdgeColor', gridColor);
        text(axP, x0(j) + colw(j)/2, i + 1.5, entries{j}, 'FontSize', 12, ...
            'HorizontalAlignment', 'center', 'VerticalAlignment', 'middle');
    end
end
note = 'Products = iterations + extrapolation attempts.  Saved = 100(1 - Aitken products / Power products).';
text(axP, 0, H + 0.45, note, 'FontSize', 9, 'Color', [0.35 0.35 0.40], ...
    'VerticalAlignment', 'top', 'Clipping', 'off');

exportgraphics(figP, 'results/comparison_pm_vs_aitken.pdf', 'ContentType', 'vector');

 
%% ---------------- Figure 1: residual histories, one figure per c ----------------
purples = [0.73 0.62 0.86;     % f = 5   light
           0.55 0.38 0.74;     % f = 10
           0.40 0.20 0.58;     % f = 20
           0.22 0.08 0.36];    % f = 50  dark
cols_f = zeros(numel(freqs), 3);
cols_f(freqs > 0, :) = purples;

for ic = 1:numel(cs)
    fig = figure('Position', [100 100 600 450]);   % one window per damping parameter
    hold on;
    for jf = 1:numel(freqs)
        r = hist{ic, jf};                          % residual history for this (c, f)
        if freqs(jf) < 0                           % pagerank_powermethod: thick black solid
            sty = {'k-', 'LineWidth', 2.2};
        elseif freqs(jf) == 0                      % plain power method via pagerank_aitken: magenta dashed
            sty = {'m--', 'LineWidth', 1.4};
        else                                       % Aitken: colored solid
            sty = {'-', 'Color', cols_f(jf,:), 'LineWidth', 1.2};
        end
        plot(1:numel(r), r, sty{:}, 'DisplayName', labels{jf});
    end
    set(gca, 'YScale', 'log'); grid on;            % log scale, grid
    yline(tol, 'r-.', 'HandleVisibility', 'off');  % tolerance line
    xlabel('iteration'); ylabel('||G(x_k)-x_k||_1');
    title(sprintf('c = %.2f', cs(ic)));
    legend('Location', 'northeast', 'FontSize', 8);

    % save each figure to its own file, e.g. results/residuals_c_0.85.pdf
    fname = sprintf('results/residuals_c_%.2f', cs(ic));
    exportgraphics(fig, [fname '.pdf'], 'ContentType', 'vector');
end
Each c now gets its own figure window and its own PDF (residuals_c_0.85.pdf, and so on), so you can include them individually in LaTeX or arrange them with subfigure/subcaption.
I used exportgraphics instead of print(..., '-dpdf'). It crops to the plot instead of leaving a full page of whitespace, which is usually what you want for a paper. It needs R2020a or later. On older versions, swap in print(fig, fname, '-dpdf') and add set(fig, 'PaperPositionMode', 'auto') before it.
I removed the first cols_f = lines(numel(freqs)) line, since it was immediately overwritten. I also moved the color setup out of the loop, since it doesn't change between plots.
cols_f(freqs > 0, :) = purples; only works if there are exactly four positive frequencies (5, 10, 20, 50). If you add or remove one, MATLAB will throw a dimension mismatch error.

change the code so it prints two at a time

matlab
%% ---------------- Figure 1: residual histories----------------
purples = [0.73 0.62 0.86;     % f = 5   light
           0.55 0.38 0.74;     % f = 10
           0.40 0.20 0.58;     % f = 20
           0.22 0.08 0.36];    % f = 50  dark
cols_f = zeros(numel(freqs), 3);
cols_f(freqs > 0, :) = purples;

perFig = 2;                                        % panels per figure
for i0 = 1:perFig:numel(cs)
    idx = i0:min(i0 + perFig - 1, numel(cs));      % c indices shown in this figure
    fig = figure('Position', [100 100 1000 420]);  % wide window for a 1-by-2 row

    for k = 1:numel(idx)
        ic = idx(k);
        subplot(1, perFig, k); hold on;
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
        set(gca, 'YScale', 'log'); grid on;
        yline(tol, 'r-.', 'HandleVisibility', 'off');   % tolerance line
        xlabel('iteration'); ylabel('||G(x_k)-x_k||_1');
        title(sprintf('c = %.2f', cs(ic)));
        legend('Location', 'northeast', 'FontSize', 8);
    end

    % e.g. results/residuals_c_0.50_0.85.pdf
    fname = 'results/residuals_c';
    for ic = idx
        fname = sprintf('%s_%.2f', fname, cs(ic));
    end
    exportgraphics(fig, [fname '.png'], 'ContentType', 'vector');
end

