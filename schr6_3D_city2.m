clear; clc; close all;
tic

%% 1. 3D Setup
N = 60; 
x = linspace(-1, 1, N);
[X, Y, Z] = meshgrid(x, x, x);
h = x(2) - x(1);
V = zeros(N, N, N);

%% 2. Randomized City Blocks
num_buildings = 12; 
block_val = 10000;
start_pos = [-0.9, -0.9, -0.9];
objetivo = [0.9, 0.8, -0.9];

rng('shuffle'); % Ensures different results every time you run

count = 0;
while count < num_buildings
    % Random center (x, y) and random width/height
    bx = -0.7 + (0.7 - (-0.7)) * rand();
    by = -0.7 + (0.7 - (-0.7)) * rand();
    bw = 0.15 + 0.15 * rand(); % Width between 0.15 and 0.3
    bh = 0.4 + 1.2 * rand();   % Height between 0.4 and 1.6
    
    % Ensure building isn't on top of Start or Goal
    dist_to_start = norm([bx, by, -1 + bh/2] - start_pos);
    dist_to_goal = norm([bx, by, -1 + bh/2] - objetivo);
    
    if dist_to_start > 0.3 && dist_to_goal > 0.3
        mask = abs(X - bx) < bw/2 & ...
               abs(Y - by) < bw/2 & ...
               Z < (-1 + bh); % Buildings grow from Z = -1 up
        V(mask) = block_val;
        count = count + 1;
    end
end

tic
%% 3. Solve H * psi = f
fprintf('Solving PDE for Random Cityscape...\n');
e = ones(N, 1);
D1 = spdiags([e -2*e e], -1:1, N, N) / h^2;
I = speye(N);
L = kron(I, kron(I, D1)) + kron(I, kron(D1, I)) + kron(D1, kron(I, I));

H = -0.5 * L + spdiags(V(:), 0, N^3, N^3);

[~, idx_obj] = min(abs(X(:)-objetivo(1)) + abs(Y(:)-objetivo(2)) + abs(Z(:)-objetivo(3)));
f = sparse(double(idx_obj), 1, 1, N^3, 1);

psi_vec = H \ f;
psi = reshape(full(psi_vec), N, N, N);

%% 4. Vector Field Generation
U = log(abs(psi) + 1e-30);
[gx, gy, gz] = gradient(U, h);
mag = sqrt(gx.^2 + gy.^2 + gz.^2) + 1e-12;
vx = gx ./ mag; vy = gy ./ mag; vz = gz ./ mag;
toc
%% 5. Continuous Trajectory Extraction
fprintf('Calculating path through obstacles...\n');
curr = start_pos; 
path = start_pos;
step_size = 0.015;
max_iters = 5000;
tic
for i = 1:max_iters
    if any(curr < -1) || any(curr > 1), break; end
    
    dx = interp3(X, Y, Z, vx, curr(1), curr(2), curr(3), 'linear');
    dy = interp3(X, Y, Z, vy, curr(1), curr(2), curr(3), 'linear');
    dz = interp3(X, Y, Z, vz, curr(1), curr(2), curr(3), 'linear');
    
    if isnan(dx), break; end
    
    curr = curr + step_size * [dx, dy, dz] / (norm([dx, dy, dz]) + 1e-12);
    path = [path; curr];
    
    if norm(curr - objetivo) < 0.07
        fprintf('Goal reached in %d steps!\n', i);
        break; 
    end
end
toc
%% 6. Visualization
figure('Color', 'w');
% Plot buildings
p = patch(isosurface(X, Y, Z, V, 500));
set(p, 'FaceColor', [0.7 0.9 0.9], 'EdgeColor', 'none', 'FaceAlpha', 1.0);

hold on;
% Plot path
plot3(path(:,1), path(:,2), path(:,3), 'r', 'LineWidth', 3);

% Markers
plot3(start_pos(1), start_pos(2), start_pos(3), 'bo', 'MarkerFaceColor', 'b', 'MarkerSize', 10);
plot3(objetivo(1), objetivo(2), objetivo(3), 'gp', 'MarkerFaceColor', 'g', 'MarkerSize', 18);

grid on; view(45, 25);
camlight; lighting gouraud;
xlabel('X'); ylabel('Y'); zlabel('Z');
title('Randomized City Pathfinding (Schrödinger Method)');
axis([-1 1 -1 1 -1 1]);
