clear; clc; close all;

%% 1. Scenario Setup
N = 800; 
x = linspace(-1, 1, N);
[X, Y] = meshgrid(x);
h = x(2) - x(1);

% Define Obstacles (V)
V = zeros(N, N);
V(hypot(X-0.2, Y-0.2) < 0.3) = 200; 
V(X > -0.6 & X < -0.4 & Y > -0.5 & Y < 0.5) = 200; 

%% 2. Global Field Phase (GPU Accelerated)
fprintf('Computing Global Wave Field...\n');
tic;

% Build Hamiltonian (Sparse matrices remain efficient on CPU)
e = ones(N, 1);
D1 = spdiags([e -2*e e], -1:1, N, N) / h^2;
L = kron(speye(N), D1) + kron(D1, speye(N));
H = -0.5 * L + spdiags(V(:), 0, N*N, N*N);

% Inject Source at Goal
objetivo = [0.8, 0.8];
[~, idx_obj] = min(abs(X(:)-objetivo(1)) + abs(Y(:)-objetivo(2)));
f = sparse(double(idx_obj), 1, 1, N*N, 1);

% --- GPU Solve ---
% If a GPU is available, move H and f to device for faster solving
if (gpuDeviceCount > 0)
    psi_vec = gpuArray(H) \ gpuArray(f);
    psi = gather(reshape(psi_vec, N, N)); % Bring back to CPU memory
else
    psi_vec = H \ f;
    psi = reshape(psi_vec, N, N);
end

% Cole-Hopf & Normalization (Element-wise operations)
U = log(abs(psi) + 1e-30); 
[gx, gy] = gradient(U, h);
mag = hypot(gx, gy) + 1e-12;
vx = gx ./ mag; 
vy = gy ./ mag;
tField = toc;
fprintf('Field generated in %.4f seconds.\n', tField);

%% 3. Multi-Agent Phase (CPU Parallel Pool)
start_points = [-0.8, -0.8; -0.8, 0.8; 0.5, -0.8; -0.2, 0.9];
num_agents = size(start_points, 1);
agent_paths = cell(num_agents, 1);
step_size = 0.015;

fprintf('Extracting %d paths in parallel...\n', num_agents);
tic;

% Start parallel pool if not already active
if isempty(gcp('nocreate')), parpool; end

parfor a = 1:num_agents
    curr = start_points(a, :);
    path_acc = curr;

    for i = 1:2000
        % Map coordinates to indices
        ix = round((curr(1) + 1) * (N-1)/2 + 1);
        iy = round((curr(2) + 1) * (N-1)/2 + 1);

        if ix < 1 || ix > N || iy < 1 || iy > N, break; end

        % Directional update
        curr = curr + step_size * [vx(iy, ix), vy(iy, ix)];
        path_acc = [path_acc; curr];

        % Goal proximity check
        if hypot(curr(1)-objetivo(1), curr(2)-objetivo(2)) < 0.05, break; end
    end
    agent_paths{a} = path_acc;
end
tAgents = toc;
fprintf('Paths extracted in %.4f seconds.\n', tAgents);

%% 4. Visualization
figure('Color', 'w');
imagesc(x, x, U); hold on; colormap(flipud(jet));
obs_mask = double(V > 0);
hObs = imagesc(x, x, obs_mask);
set(hObs, 'AlphaData', obs_mask * 0.7, 'CData', zeros(N,N,3)); 

colors = lines(num_agents);
for a = 1:num_agents
    p = agent_paths{a};
    plot(p(:,1), p(:,2), 'Color', colors(a,:), 'LineWidth', 2);
    plot(start_points(a,1), start_points(a,2), 'o', 'MarkerFaceColor', colors(a,:));
end
plot(objetivo(1), objetivo(2), 'gp', 'MarkerFaceColor', 'g', 'MarkerSize', 15);
axis image; axis xy; title('Parallel Multi-Agent Schrödinger Navigation');