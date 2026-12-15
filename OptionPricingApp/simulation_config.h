#pragma once

#include <Eigen/Dense>
#include <algorithm>
#include <cstddef>
#include <cmath>
#include <stdexcept>
#include <vector>
#include <string>

/**
 * @brief Container holding market inputs and network log-variance parameters
 * for an N-asset basket.
 */
struct SimulationConfig {
    // === Market & Simulation Dimensions ===
    int num_assets;           // Number of stocks in the basket (N)
    int num_paths;            // Total Monte Carlo paths (e.g., 50,000)
    int num_steps;            // Number of daily time steps to maturity (T)
    double dt;                // Temporal increment (typically 1.0 / 252.0)
    double risk_free_rate;    // Risk-free interest rate (r)
    std::vector<double> time_grid; // Optional explicit time points, including time zero

    // === Multi-Asset Market Vectors (N x 1) ===
    Eigen::VectorXd S0;       // Initial asset prices at t=0
    Eigen::VectorXd q;        // Dividend yields for each asset

    // === Network Log-Variance Parameter Vectors (N x 1) ===
    Eigen::VectorXd kappa;    // Mean-reversion speeds
    Eigen::VectorXd theta;    // Idiosyncratic long-run log-variance targets
    Eigen::VectorXd gamma;    // Network coupling intensities
    Eigen::VectorXd xi;       // Volatility-of-volatility scales
    Eigen::VectorXd rho;      // Asset-specific leverage correlation coefficients
    Eigen::VectorXd X0;       // Initial log-variance states at t=0 (ln(v0))

    // === Static Network Topology Matrix (N x N) ===
    Eigen::MatrixXd W;        // Row-normalized spatial weight matrix
    
    // === Equity Return Correlations via Cholesky Decomposition ===
    Eigen::MatrixXd L;        // Lower triangular matrix from Cholesky decomposition of correlation matrix

    // === Metadata ===
    std::vector<std::string> tickers; // Order matching the matrix rows

    double time_at_step(int step) const {
        return time_grid.empty() ? step * dt : time_grid[step];
    }

    double step_size(int step) const {
        return time_grid.empty() ? dt : time_grid[step] - time_grid[step - 1];
    }

    int maturity_step(double maturity) const {
        const double tolerance = 1e-12 * std::max(1.0, std::abs(maturity));
        if (!std::isfinite(maturity) || maturity < 0.0 ||
            maturity > time_at_step(num_steps) + tolerance) {
            throw std::invalid_argument("Option maturity lies outside the simulation grid.");
        }
        int step;
        if (time_grid.empty()) {
            step = static_cast<int>(std::round(maturity / dt));
        } else {
            const auto it = std::lower_bound(time_grid.begin(), time_grid.end(), maturity);
            step = static_cast<int>(it - time_grid.begin());
            if (step > 0 && (it == time_grid.end() || maturity - *(it - 1) < *it - maturity)) {
                --step;
            }
        }
        if (step > num_steps || std::abs(time_at_step(step) - maturity) > tolerance) {
            throw std::invalid_argument("Option maturity must coincide with a simulation time point.");
        }
        return step;
    }

    /**
     * @brief Validates the dimensions of the parameter vectors and matrices
     * to prevent out-of-bounds runtime memory faults in Eigen loops.
     */
    bool validate() const {
        if (num_assets <= 0 || num_paths <= 0 || num_steps <= 0) return false;
        if (time_grid.empty()) {
            if (!std::isfinite(dt) || dt <= 0.0) return false;
        } else {
            if (time_grid.size() != static_cast<std::size_t>(num_steps) + 1 || time_grid.front() != 0.0) return false;
            for (int step = 1; step <= num_steps; ++step) {
                if (!std::isfinite(time_grid[step]) || time_grid[step] <= time_grid[step - 1]) return false;
            }
        }
        if (S0.size() != num_assets) return false;
        if (q.size() != num_assets) return false;
        if (kappa.size() != num_assets) return false;
        if (theta.size() != num_assets) return false;
        if (gamma.size() != num_assets) return false;
        if (xi.size() != num_assets) return false;
        if (rho.size() != num_assets) return false;
        if (X0.size() != num_assets) return false;
        if (W.rows() != num_assets || W.cols() != num_assets) return false;
        if (L.rows() != num_assets || L.cols() != num_assets) return false;
        return true;
    }
};
