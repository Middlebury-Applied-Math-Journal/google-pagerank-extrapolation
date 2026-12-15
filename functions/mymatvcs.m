%MAKE_MATVEC_FIGURE  Matrix-vector product cost: table and bar chart.
%
%  Reads the results of the Section 5 experiment
%
%  Definitions (same as in the paper)
%    Products = iterations + extrapolation attempts (every application of the
%               PageRank operator: power step, residual test, or candidate test).
%    Power    = matvecs of the plain power method (f = 0).
%    Best     = fewest matvecs among the converged runs with f > 0.
%    Saved    = 100*(1 - Best/Power); positive means Aitken did less work.
%
% 
%% ---- 1. load the experiment results -------------------------------------
if ~exist('T', 'var') || ~istable(T) || ~ismember('matvecs', T.Properties.VariableNames)
    T = readtable(fullfile('results', 'pagerank_results.csv'));
end
if ~exist('tol', 'var'), tol = 1e-10; end          % stopping tolerance used in the runs
if ~exist('results', 'dir'), mkdir('results'); end

cs = unique(T.c)';                                 % damping parameters, ascending
nc = numel(cs);

%% ---- 2. compare each c: power method vs best Aitken frequency -----------
power_mv = zeros(nc, 1);                           % matvecs, plain power method (f = 0)
best_mv  = zeros(nc, 1);                           % matvecs, best Aitken run (f > 0)
best_f   = zeros(nc, 1);                           % frequency of the best Aitken run
saved    = zeros(nc, 1);                           % percent of products saved

for i = 1:nc
    isc = abs(T.c - cs(i)) < 1e-12;                % rows belonging to this c
    P = T(isc & T.f == 0 & T.converged == 1, :);   % baseline row
    Q = T(isc & T.f >  0 & T.converged == 1, :);   % converged Aitken rows
    assert(height(P) == 1, 'Expected one converged f = 0 row for c = %.2f.', cs(i));
    assert(height(Q) >= 1, 'No converged Aitken run for c = %.2f.', cs(i));

    % The standalone power-method code (f = -1), if present, must agree with f = 0.
    S = T(isc & T.f == -1, :);
    if ~isempty(S) && (S.matvecs ~= P.matvecs || S.iters ~= P.iters)
        warning('c = %.2f: standalone power method (%d) and f = 0 (%d) differ.', ...
            cs(i), S.matvecs, P.matvecs);
    end

    [m, ib]     = min(Q.matvecs);                  % fewest products among f > 0
    power_mv(i) = P.matvecs;
    best_mv(i)  = m;
    best_f(i)   = Q.f(ib);
    saved(i)    = 100 * (1 - m / P.matvecs);
end

%% ---- 3. print the table --------------------------------------------------
fprintf('\nCost of matrix-vector products\n');
fprintf('%6s %8s %16s %8s\n', 'c', 'Power', 'Best Aitken', 'Saved');
for i = 1:nc
    if saved(i) > 0
        lab = sprintf('%d (f = %d)', best_mv(i), best_f(i));
    else
        lab = sprintf('%d', best_mv(i));           % no gain: no frequency to report
    end
    fprintf('%6.2f %8d %16s %7.1f%%\n', cs(i), power_mv(i), lab, max(saved(i), 0));
end
fprintf('Products = iterations + extrapolation attempts.\n');
fprintf('All %d runs converged: %d; largest final residual: %.3e (tol = %.0e)\n', ...
    height(T), all(T.converged == 1), max(T.final_res), tol);

%% ---- 4. LaTeX table (needs \usepackage{booktabs}) -----------------------
fid = fopen(fullfile('results', 'matvec_table.tex'), 'w');
fprintf(fid, '\\begin{tabular}{cccc}\n\\toprule\n');
fprintf(fid, '$c$ & Power & Best Aitken & Saved \\\\\n\\midrule\n');
for i = 1:nc
    if saved(i) > 0
        fprintf(fid, '%.2f & %d & %d ($f = %d$) & %.1f\\%% \\\\\n', ...
            cs(i), power_mv(i), best_mv(i), best_f(i), saved(i));
    else
        fprintf(fid, '%.2f & %d & %d & 0\\%% \\\\\n', cs(i), power_mv(i), best_mv(i));
    end
end
fprintf(fid, '\\bottomrule\n\\end{tabular}\n');
fclose(fid);

%% ---- 5. bar chart --------------------------------------------------------
lightPurple = [0.62 0.56 0.70];                    % power method
darkPurple  = [0.33 0.17 0.41];                    % best Aitken
orange      = [0.75 0.35 0.10];                    % saving labels

fig = figure('Color', 'w', 'Position', [100 100 700 380]);
ax  = axes(fig, 'Position', [0.05 0.24 0.92 0.66]);   % extra room below for the labels
hold(ax, 'on');

b = bar(ax, [power_mv, best_mv], 'grouped', 'BarWidth', 0.8);
b(1).FaceColor = lightPurple;  b(1).EdgeColor = 'none';
b(2).FaceColor = darkPurple;   b(2).EdgeColor = 'none';

ymax = 1.15 * max(power_mv);                       % headroom for the value labels
ylim(ax, [0 ymax]);

for k = 1:2                                        % value on top of each bar
    xt  = b(k).XEndPoints;
    yt  = b(k).YEndPoints;
    lab = arrayfun(@(v) sprintf('%d', v), b(k).YData, 'UniformOutput', false);
    text(ax, xt, yt, lab, 'HorizontalAlignment', 'center', ...
        'VerticalAlignment', 'bottom', 'FontSize', 10);
end

set(ax, 'XTick', 1:nc, 'XTickLabel', arrayfun(@(c) sprintf('%.2f', c), cs, 'UniformOutput', false), ...
    'FontSize', 11, 'Box', 'off', 'TickLength', [0 0], 'YColor', 'none');

for i = 1:nc                                       % saving under each damping value
    if saved(i) > 0
        s = sprintf('%c%.1f%%', char(8722), saved(i));   % unicode minus sign
    else
        s = '0%';
    end
    text(ax, i, -0.10 * ymax, s, 'HorizontalAlignment', 'center', ...
        'Color', orange, 'FontWeight', 'bold', 'FontSize', 10, 'Clipping', 'off');
end

% x-axis label placed below the saving labels (xlabel would overlap them)
text(ax, mean(1:nc), -0.25 * ymax, 'damping parameter c', ...
    'HorizontalAlignment', 'center', 'FontSize', 11, 'Clipping', 'off');
legend(ax, {'Power method', 'Best Aitken'}, 'Location', 'northwest', ...
    'Box', 'off', 'Orientation', 'horizontal', 'FontSize', 11);
title(ax, 'Matrix-vector products to reach the tolerance', ...
    'FontWeight', 'normal', 'FontSize', 12);

exportgraphics(fig, fullfile('results', 'matvec_products.pdf'), 'ContentType', 'vector');

%% - printing the table

colw = [1.0 1.2 2.0 1.3];                          % relative column widths
x0   = [0 cumsum(colw)];                           % left edge of each column
W    = sum(colw);
H    = nc + 1;                                     % header row + one row per c
gridColor = [0.80 0.80 0.80];

figT = figure('Color', 'w', 'Position', [100 100 560 55*H + 70]);
axT  = axes(figT, 'Position', [0.03 0.16 0.94 0.80]);
hold(axT, 'on');
set(axT, 'XLim', [0 W], 'YLim', [0 H], 'YDir', 'reverse');
axis(axT, 'off');

headers = {'c', 'Power', 'Best Aitken', 'Saved'};
for j = 1:4                                        % header row
    rectangle(axT, 'Position', [x0(j) 0 colw(j) 1], ...
        'FaceColor', darkPurple, 'EdgeColor', gridColor);
    text(axT, x0(j) + 0.12, 0.5, headers{j}, 'Color', 'w', 'FontWeight', 'bold', ...
        'FontSize', 12, 'VerticalAlignment', 'middle');
end

for i = 1:nc                                       % one row per damping parameter
    if saved(i) > 0
        bestLab  = sprintf('%d (f = %d)', best_mv(i), best_f(i));
        savedLab = sprintf('%.1f%%', saved(i));
    else
        bestLab  = sprintf('%d', best_mv(i));
        savedLab = '0%';
    end
    entries = {sprintf('%.2f', cs(i)), sprintf('%d', power_mv(i)), bestLab, savedLab};
    for j = 1:4
        rectangle(axT, 'Position', [x0(j) i colw(j) 1], ...
            'FaceColor', 'w', 'EdgeColor', gridColor);
        text(axT, x0(j) + 0.12, i + 0.5, entries{j}, 'FontSize', 12, ...
            'VerticalAlignment', 'middle');
    end
end

note = sprintf(['Products = iterations + extrapolation attempts. ' ...
    'Every run converged to a residual below %.0e.'], tol);
text(axT, 0, H + 0.45, note, 'FontSize', 9, 'Color', [0.35 0.35 0.40], ...
    'VerticalAlignment', 'top', 'Clipping', 'off');

exportgraphics(figT, fullfile('results', 'matvec_table.pdf'), 'ContentType', 'vector');