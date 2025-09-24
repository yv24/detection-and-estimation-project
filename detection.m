clc; clear;

%% Load Data
data = readmatrix('Draft5.txt');
V = data(:,1);
I_clean = data(:,2);  % Clean I-V data

%% Add Gaussian Noise
noise_std = 0.05;  % 5% of max current
I_noisy = I_clean + noise_std * max(I_clean) * randn(size(I_clean));

%% Define Single-Diode Model Function
% theta = [I_L, I_0, n, R_s, R_sh]
q = 1.602e-19;  % Electron charge [C]
k = 1.381e-23;  % Boltzmann constant [J/K]
T = 300;        % Temperature in Kelvin
Vt = (k*T)/q;   % Thermal voltage

single_diode_model = @(V, theta) ...
    theta(1) - theta(2) .* (exp((V + theta(4) .* theta(1)) ./ (theta(3) * Vt)) - 1) ...
    - (V + theta(4) .* theta(1)) ./ theta(5);

model_fun = @(theta, V) single_diode_model(V, theta);

%% Parameter Initialization (Adjusted for Low-Current Data)
theta0 = [0.12, 1e-10, 1.2, 0.01, 10];  % Initial guess
lb = [0, 1e-15, 0.5, 0, 1];            % Lower bounds
ub = [0.2, 1e-7, 2.5, 1, 100];         % Upper bounds

options = optimoptions('lsqcurvefit', ...
    'Display', 'off', ...
    'MaxIterations', 1000, ...
    'MaxFunctionEvaluations', 1e5);

%% Parameter Estimation
[theta_est, ~] = lsqcurvefit(model_fun, theta0, V, I_noisy, lb, ub, options);

% Display Estimated Parameters
fprintf('\nEstimated Parameters:\n');
param_names = {'I_L', 'I_0', 'n', 'R_s', 'R_sh'};
for j = 1:length(theta_est)
    fprintf('%s = %.4e\n', param_names{j}, theta_est(j));
end

%% Plot Model Fit vs. Data
I_fit = single_diode_model(V, theta_est);
figure;
plot(V, I_clean, 'k--', 'LineWidth', 1.5, 'DisplayName', 'Noise-Free Data');
hold on;
plot(V, I_noisy, 'ro', 'DisplayName', 'Noisy Data');
plot(V, I_fit, 'b-', 'LineWidth', 2, 'DisplayName', 'Model Fit');
xlabel('Voltage (V)'); ylabel('Current (A)');
legend('Location', 'southwest'); grid on;
title('Single-Diode Model Fit with Noise');
savefig('model_fit.fig');  % Save model fit figure

%% Bootstrapping for Confidence Intervals
N_boot = 1000;
theta_boot = zeros(N_boot, length(theta0));
rng(1);  % Reproducibility

for i = 1:N_boot
    idx = randsample(length(V), length(V), true);
    V_sample = V(idx);
    I_sample = I_noisy(idx);
    try
        theta_i = lsqcurvefit(model_fun, theta0, V_sample, I_sample, lb, ub, options);
        theta_boot(i, :) = theta_i;
    catch
        theta_boot(i, :) = NaN;  % Skip failed fits
    end
end

% Remove NaNs (failed fits)
theta_boot = theta_boot(~any(isnan(theta_boot), 2), :);

%% Compute 95% Confidence Intervals
CI = prctile(theta_boot, [2.5, 97.5]);

fprintf('\n95%% Confidence Intervals:\n');
for j = 1:length(theta0)
    fprintf('%s: [%.4e, %.4e]\n', param_names{j}, CI(1,j), CI(2,j));
end

%% Plot Bootstrap Distributions
figure;
for j = 1:length(theta0)
    subplot(2,3,j);
    histogram(theta_boot(:,j), 30);
    title(param_names{j});
    xlabel('Value'); ylabel('Frequency');
    grid on;
end
drawnow;           
pause(0.5);        
savefig('bootstrap_distributions');  % Save 
