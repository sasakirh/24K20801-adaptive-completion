function run_kfmc(file, code)
% Settings of KFMC (Fan and Udell, CVPR 2019) used in the paper, with the authors' KFMC.m (not included here).
%   file: written by "python run_trial.py CASE TRIAL export --file kfmc.mat"; the completion z is added to it.
%   code: folder of https://github.com/jicongfan/Online-high-rank-matrix-completion
addpath(code);
s = load(file);
options = struct('gamma', 1.1, 'eta', 0.5, 'maxiter', 500, 'tolX', 1e-5);
M = size(s.x, 1);
best = inf;
for d = [M, 2*M]                                     % size of the dictionary
    for c = {{'poly', .1}, {'poly', 1}, {'rbf', 1e-4}, {'rbf', 1e-3}}
        z = fit(s.xv, s.train, d, c{1}{:}, options);
        e = sum((z(s.hold) - s.held(s.hold)).^2) / sum(s.held(s.hold).^2);
        fprintf('held-out error %.6f: d=%d, %s, %g\n', e, d, c{1}{:});
        if e < best
            best = e;
            chosen = {d, c{1}{:}};
        end
    end
end
z = fit(s.x, s.observed, chosen{:}, options);
fprintf('selected: d=%d, %s, %g\n', chosen{:});
save(file, 'z', '-append');
end

function z = fit(x, observed, d, family, reg, options)
rng(126);
if strcmp(family, 'poly')
    ker = struct('type', 'poly', 'par', [1 2]);      % (x'y + 1)^2
else
    ker = struct('type', 'rbf', 'par', [], 'par_c', 1);
end
[~, z] = evalc('KFMC(x, double(observed), d, reg, reg, ker, options)');
end
