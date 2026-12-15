#pragma once

#include "simulation_runner.h"
#include <iomanip>
#include <istream>
#include <ostream>
#include <utility>

struct SurfaceQuote {
    int asset_idx;
    double strike;
    double maturity;
    char side;
    char exercise;
};

// Read a pricing request from stdin and write one CSV row per quote in request order.
inline void price_surface(std::istream& input, std::ostream& output) {
    SimulationConfig config{};
    int seed;
    int quote_count;
    if (!(input >> config.num_assets >> quote_count >> config.num_paths >> seed >> config.risk_free_rate) ||
        config.num_assets <= 0 || quote_count <= 0 || config.num_paths <= 0 ||
        !std::isfinite(config.risk_free_rate)) {
        throw std::invalid_argument("Expected a valid surface request header.");
    }
    config.dt = 1.0 / 252.0;
    config.S0.resize(config.num_assets);
    config.q.resize(config.num_assets);
    config.X0.resize(config.num_assets);
    config.theta.resize(config.num_assets);
    config.kappa.resize(config.num_assets);
    config.xi.resize(config.num_assets);
    config.rho.resize(config.num_assets);
    config.gamma.resize(config.num_assets);
    for (int i = 0; i < config.num_assets; ++i) {
        if (!(input >> config.S0(i) >> config.q(i) >> config.X0(i) >> config.theta(i)
                    >> config.kappa(i) >> config.xi(i) >> config.rho(i) >> config.gamma(i)) ||
            config.S0(i) <= 0.0 || config.kappa(i) < 0.0 || config.xi(i) < 0.0 ||
            std::abs(config.rho(i)) > 1.0 || config.gamma(i) < 0.0) {
            throw std::invalid_argument("Invalid surface asset configuration.");
        }
    }

    config.W.resize(config.num_assets, config.num_assets);
    config.L.resize(config.num_assets, config.num_assets);
    for (auto* matrix : {&config.W, &config.L}) {
        for (int i = 0; i < config.num_assets; ++i) {
            for (int j = 0; j < config.num_assets; ++j) {
                if (!(input >> (*matrix)(i, j))) {
                    throw std::invalid_argument("Missing or invalid surface matrix entry.");
                }
            }
        }
    }
    if (!config.W.allFinite() || !config.L.allFinite() || (config.W.array() < 0.0).any() ||
        (config.W.rowwise().sum().array() - 1.0).abs().maxCoeff() > 1e-8 ||
        (config.L.rowwise().squaredNorm().array() - 1.0).abs().maxCoeff() > 1e-8 ||
        !config.L.isLowerTriangular(1e-8) || (config.L.diagonal().array() <= 0.0).any()) {
        throw std::invalid_argument("Expected row-normalized W and a Cholesky factor of a correlation matrix.");
    }

    std::vector<SurfaceQuote> quotes(quote_count);
    std::vector<double> maturities;
    maturities.reserve(quote_count);
    for (auto& quote : quotes) {
        if (!(input >> quote.asset_idx >> quote.strike >> quote.maturity >> quote.side >> quote.exercise) ||
            quote.asset_idx < 0 || quote.asset_idx >= config.num_assets ||
            quote.strike <= 0.0 || !std::isfinite(quote.strike) ||
            (quote.side != 'C' && quote.side != 'P') ||
            (quote.exercise != 'E' && quote.exercise != 'A')) {
            throw std::invalid_argument("Invalid option quote in surface request.");
        }
        maturities.push_back(quote.maturity);
    }

    SimulationRunner::set_time_grid(config, std::move(maturities));
    NetworkSimulator simulator(config, seed);
    simulator.simulate();
    const auto& spots = simulator.get_asset_paths();
    const auto& variances = simulator.get_log_variance_paths();
    EuropeanPricer<EuropeanCall> european_call(config, spots);
    EuropeanPricer<EuropeanPut> european_put(config, spots);
    AmericanPricer<AmericanCall> american_call(config, spots, variances, config.W);
    AmericanPricer<AmericanPut> american_put(config, spots, variances, config.W);

    output << "PRICE\n" << std::setprecision(17);
    for (const auto& quote : quotes) {
        const auto [asset, strike, maturity, side, exercise] = quote;
        double price;
        if (exercise == 'E') {
            price = side == 'C' ? european_call.price_asset_option(asset, EuropeanCall(strike, maturity))
                                : european_put.price_asset_option(asset, EuropeanPut(strike, maturity));
        } else {
            price = side == 'C' ? american_call.price_asset_option(asset, AmericanCall(strike, maturity))
                                : american_put.price_asset_option(asset, AmericanPut(strike, maturity));
        }
        if (!std::isfinite(price)) {
            throw std::runtime_error("Surface pricing produced a non-finite price.");
        }
        output << price << '\n';
    }
}
