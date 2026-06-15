clear; clc; close all;


%% 1. Environment Configuration
N = 1000; % Resolution
x = linspace(-1, 1, N);
[X, Y] = meshgrid(x);
h = x(2) - x(1);

% Define Obstacles (V)
V = zeros(N, N);
% Circular Obstacle
cx = 0.2; cy = 0.2; r = 0.3; 
V(sqrt((X-cx).^2 + (Y-cy).^2) < r) = 200; 
% Rectangular Wall
V(X > -0.6 & X < -0.4 & Y > -0.5 & Y < 0.5) = 200; 

tic
%% 2. Schrödinger Field Solve
% Laplacian Operator (Standard 5-point stencil)
e = ones(N, 1);
D1 = spdiags([e -2*e e], -1:1, N, N) / h^2;
L = kron(speye(N), D1) + kron(D1, speye(N));

% Hamiltonian: H = -alpha * Laplacian + Potential V
alpha=5;
H = -alpha * L + spdiags(V(:), 0, N*N, N*N);

% Goal Definition (Source Term)
objetivo = [0.8, 0.8];
[~, idx_obj] = min(abs(X(:)-objetivo(1)) + abs(Y(:)-objetivo(2)));
f = sparse(double(idx_obj), 1, 1, N*N, 1);

% Solve for the wave function Psi
psi_vec = H \ f;
psi = reshape(psi_vec, N, N);

%% 3. Cole-Hopf & Field Normalization (The "Anti-Stall" Logic)
% We add a tiny epsilon (1e-30) to ensure U remains valid everywhere
U = log(abs(psi) + 1e-30); 
[gx, gy] = gradient(U, h);

% IMPORTANT: Normalize the velocity vectors
% This prevents the agent from slowing down when the wave signal is weak
mag = hypot(gx, gy) + 1e-12;
vx = gx ./ mag; 
vy = gy ./ mag;

toc % Computational time check


%% 4. Trajectory Extraction (Gradient Descent)
start = [-0.8, -0.8];
curr = start;
path = start;
step_size = 0.015; % Constant displacement per iteration
max_iters = 2000;

tic
for i = 1:max_iters
    % Map continuous coordinates [-1, 1] to matrix indices [1, N]
    ix = round((curr(1) + 1) * (N-1)/2 + 1);
    iy = round((curr(2) + 1) * (N-1)/2 + 1);

    % Break if agent leaves the boundary
    if ix < 1 || ix > N || iy < 1 || iy > N, break; end

    % Fetch normalized direction
    dx = vx(iy, ix);
    dy = vy(iy, ix);

    % Update position (Moving 'downhill' in the potential U)
    curr = curr + step_size * [dx, dy];
    path = [path; curr];

    % Stopping condition: Near the goal
    if hypot(curr(1)-objetivo(1), curr(2)-objetivo(2)) < 0.05
        break; 
    end
end
toc 

%% 5. Visualization (Drawing Obstacles and Path)
figure('Color', 'w', 'Position', [100, 100, 900, 700]);

% Background: Log-Potential Field U
imagesc(x, x, U); hold on;
colormap(flipud(jet)); 
c = colorbar; c.Label.String = 'Log-Potential (U)';

% Draw Solid Obstacles
obs_mask = double(V > 0);
hObs = imagesc(x, x, obs_mask);
% We color the obstacles dark gray/black with a slight transparency
set(hObs, 'AlphaData', obs_mask * 0.8, 'CData', zeros(N,N,3)); 

% Plot Trajectory, Start, and Goal
plot(path(:,1), path(:,2), 'w', 'LineWidth', 2.5);
plot(start(1), start(2), 'ro', 'MarkerFaceColor', 'r', 'MarkerSize', 10);
plot(objetivo(1), objetivo(2), 'gp', 'MarkerFaceColor', 'g', 'MarkerSize', 18);

axis image; axis xy;
title('Complete Schrödinger Path Planning');
xlabel('X-coordinate'); ylabel('Y-coordinate');
grid on; set(gca, 'Layer', 'top');