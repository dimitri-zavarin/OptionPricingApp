#include <iostream>
#include <vector>
#include <string>
#include <iomanip>
#include <cstdio>
#include <Eigen/Dense>
#include <fstream>
#include <sstream>

#include "simulation_config.h"
#include "network_simulator.h"
#include "network_pricers.h"
#include "config_loader.h"
#include "simulation_runner.h"
#include "surface_pricer.h"

/**
 * @brief Prints a formatted table of option prices from simulation results.
 */
void print_results(const std::string& regime_name,
                   const SimulationConfig& config_,
                   const SimulationResults& results_,
                   double strike_,
                   double maturity_) {
    std::cout << "\n==================================================================================================" << std::endl;
    std::cout << " REGIME CONFIGURATION: " << regime_name << std::endl;
    std::cout << "==================================================================================================" << std::endl;

    // --- Print Structural Parameters ---
    std::cout << "--- NETWORK LOG-VARIANCE PARAMETER MATRIX ---\n";
    std::cout << "Ticker    S0        q         Kappa     Theta     X0        Gamma     Xi        Rho\n";
    std::cout << "--------------------------------------------------------------------------------------------------\n";
    for (int i = 0; i < config_.num_assets; ++i) {
        printf("%-9s %-9.1f %-9.2f %-9.2f %-9.2f %-9.2f %-9.2f %-9.2f %-9.2f\n",
            config_.tickers[i].c_str(), config_.S0(i), config_.q(i), config_.kappa(i),
            config_.theta(i), config_.X0(i), config_.gamma(i), config_.xi(i), config_.rho(i));
    }
    std::cout << "--------------------------------------------------------------------------------------------------\n";

    // --- Print Option Prices ---
    std::cout << "\n--- DERIVATIVES SURFACE VALUATIONS (T = " << std::fixed << std::setprecision(4) 
              << maturity_ << " Year, Strike = " << strike_ << ") ---\n";
    std::cout << "Ticker  Euro Call      Amer Call      Call Prem      Euro Put       Amer Put       Put Prem\n";
    std::cout << "--------------------------------------------------------------------------------------------------\n";

    for (int i = 0; i < config_.num_assets; ++i) {
        double c_prem = results_.american_call_prices[i] - results_.european_call_prices(i);
        double p_prem = results_.american_put_prices[i] - results_.european_put_prices(i);

        printf("%-7s %-14.4f %-14.4f %-14.4f %-14.4f %-14.4f %-14.4f\n",
            config_.tickers[i].c_str(),
            results_.european_call_prices(i),
            results_.american_call_prices[i],
            c_prem,
            results_.european_put_prices(i),
            results_.american_put_prices[i],
            p_prem);
    }
}

int main(int argc, char** argv) try {
    if (argc == 2 && std::string(argv[1]) == "--price-surface") {
        price_surface(std::cin, std::cout);
        return 0;
    }

    // Legacy single-strike interface for the standalone example.
    if (argc == 8) {
        SimulationConfig config;
        config.num_assets = 11;
        config.num_paths = 100;
        config.num_steps = 252;
        config.dt = 1.0 / 252.0;
        config.risk_free_rate = 0.04;
        config.S0 = Eigen::VectorXd::Constant(11, 100.0);
        config.q = Eigen::VectorXd::Zero(11);
        config.kappa = Eigen::VectorXd::Constant(11, std::stod(argv[1]));
        config.theta = Eigen::VectorXd::Constant(11, std::stod(argv[2]));
        config.xi = Eigen::VectorXd::Constant(11, std::stod(argv[3]));
        config.gamma = Eigen::VectorXd::Constant(11, std::stod(argv[4]));
        config.rho = Eigen::VectorXd::Constant(11, std::stod(argv[5]));
        config.L = Eigen::MatrixXd::Identity(11, 11);
        config.W = Eigen::MatrixXd::Identity(11, 11);
        config.tickers = {"AAPL", "CRUS", "SWKS", "BBY", "MU", "QRVO", "NVDA", "SMCI", "MPWR", "AVT", "AMAT"};
        config.X0 = Eigen::VectorXd::Constant(11, -3.2);

        double strike = std::stod(argv[6]);
        double maturity = std::stod(argv[7]);
        if (!std::isfinite(strike) || strike <= 0.0 || !std::isfinite(maturity) || maturity <= 0.0) {
            throw std::invalid_argument("Strike and maturity must be positive and finite.");
        }

        // Run simulation
        SimulationResults results = SimulationRunner::run_simulation(config, strike, maturity, 42, false);
        
        // Output CSV
        std::cout << "ASSET,EU_CALL,EU_PUT,AM_CALL,AM_PUT\n";
        for (int i = 0; i < 11; ++i) {
            std::cout << i << ","
                      << results.european_call_prices(i) << ","
                      << results.european_put_prices(i) << ","
                      << results.american_call_prices(i) << ","
                      << results.american_put_prices(i) << "\n";
        }
        
        return 0;
    }
    if (argc != 1) {
        throw std::invalid_argument("Expected --price-surface or kappa theta xi gamma rho strike maturity.");
    }
    
    std::cout << "=================================================================\n";
    std::cout << "          SPATIOTEMPORAL GRAPH LAPLACIAN ANALYSIS\n";
    std::cout << "       (11-NODE TECH SUPPLY CHAIN W/ CSV MATRIX LOADING)\n";
    std::cout << "=================================================================\n";

    int num_assets = 11;
    std::vector<std::string> tickers = {
        "AAPL", "CRUS", "SWKS", "BBY", "MU", "QRVO", "NVDA", "SMCI", "MPWR", "AVT", "AMAT"
    };

    // --- Base Configuration ---
    SimulationConfig config;
    config.num_assets = num_assets;
    config.num_paths = 50000;
    config.num_steps = 252;
    config.dt = 1.0 / 252.0;
    config.risk_free_rate = 0.04;
    config.tickers = tickers;

    // Standardize initial baseline parameters
    config.S0 = Eigen::VectorXd::Constant(num_assets, 100.0);
    config.kappa = Eigen::VectorXd::Constant(num_assets, 2.0);
    config.theta = Eigen::VectorXd::Constant(num_assets, -3.20);
    config.X0 = Eigen::VectorXd::Constant(num_assets, -3.20);
    config.gamma = Eigen::VectorXd::Constant(num_assets, 0.80);
    config.xi = Eigen::VectorXd::Constant(num_assets, 0.60);
    config.rho = Eigen::VectorXd::Constant(num_assets, -0.70);

    config.q = Eigen::VectorXd::Zero(num_assets);
    config.q(0) = 0.05;   // AAPL
    config.q(4) = 0.02;   // MU
    config.q(6) = 0.00;   // NVDA
    config.q(10) = 0.03;  // AMAT

    // --- File I/O: Load Python Matrices ---
    std::string cholesky_file = "cholesky_L_matrix.csv";
    std::string w_matrix_file = "calibrated_W_matrix.csv";

    if (!ConfigLoader::load_matrices_into_config(config, cholesky_file, w_matrix_file)) {
        std::cerr << "\n[FATAL] Exiting simulation due to matrix loading failure.\n";
        return 1;
    }

    // ========================================================================
    // REGIME 1: Baseline Market (Stable parameters, no localized shocks)
    // ========================================================================
    SimulationResults baseline_results = SimulationRunner::run_simulation(config, 100.0, 1.0, 42, false);
    print_results("1. BASELINE MARKET (STABLE PARAMETERS)", config, baseline_results, 100.0, 1.0);

    // ========================================================================
    // REGIME 2: The Volatility Injection Case (Apple Anchors Down)
    // ========================================================================
    SimulationConfig config_injection = config;
    config_injection.X0(0) = -1.00;     // AAPL massive immediate volatility spike
    config_injection.theta(0) = -1.00;  // AAPL massive long-term structural volatility

    SimulationResults injection_results = SimulationRunner::run_simulation(config_injection, 100.0, 1.0, 42, true);
    print_results("2. VOLATILITY INJECTION (AAPL SHOCKS THE NETWORK)", config_injection, injection_results, 100.0, 1.0);

    return 0;
} catch (const std::exception& error) {
    std::cerr << "OptionPricingApp: " << error.what() << '\n';
    return 1;
}
