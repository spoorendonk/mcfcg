#include <unistd.h>

#include <algorithm>
#include <array>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <utility>

#include "mcfcg/cg/master.h"
#include "mcfcg/cg/master_base.h"
#include "mcfcg/cg/path_cg.h"
#include "mcfcg/cg/tree_cg.h"
#include "mcfcg/cg/tree_master.h"
#include "mcfcg/instance.h"
#include "mcfcg/lp/lp_solver.h"
#include "mcfcg/source/source_lp.h"
#include "mcfcg_version.h"  // generated: cmake/Version.cmake

// Demand coefficients for TNTP instances (from paper's coefs.csv). A constexpr
// table, not a static map, so no static initializer can throw.
static constexpr std::array<std::pair<std::string_view, double>, 9> TNTP_COEFS = {{
    {"Austin", 6.0},
    {"Barcelona", 5050.0},
    {"BerlinCenter", 0.5},
    {"Birmingham", 0.9},
    {"ChicagoRegional", 4.1},
    {"ChicagoSketch", 2.4},
    {"Philadelphia", 7.0},
    {"Sydney", 1.9},
    {"Winnipeg", 2000.0},
}};

// Extract city name from TNTP path: "some/dir/CityName_net.tntp" -> "CityName"
static std::string tntp_city_name(const std::string& net_path) {
    auto slash = net_path.rfind('/');
    auto start = (slash == std::string::npos) ? 0 : slash + 1;
    auto underscore = net_path.find('_', start);
    if (underscore == std::string::npos) {
        return "";
    }
    return net_path.substr(start, underscore - start);
}

// Derive trips path from net path, preserving .gz suffix:
//   CityName_net.tntp    -> CityName_trips.tntp
//   CityName_net.tntp.gz -> CityName_trips.tntp.gz
static std::string tntp_trips_path(const std::string& net_path) {
    std::string suffix = "_net.tntp.gz";
    auto pos = net_path.rfind(suffix);
    if (pos != std::string::npos) {
        return net_path.substr(0, pos) + "_trips.tntp.gz";
    }
    suffix = "_net.tntp";
    pos = net_path.rfind(suffix);
    if (pos != std::string::npos) {
        return net_path.substr(0, pos) + "_trips.tntp";
    }
    return "";
}

static bool is_tntp_net(const std::string& path) {
    return path.ends_with("_net.tntp") || path.ends_with("_net.tntp.gz");
}

static void print_usage(std::FILE* out) {
    std::fputs(
        "mcfcg_cli: column generation for minimum-cost multicommodity flow\n"
        "\n"
        "Usage: mcfcg_cli <instance> [options]\n"
        "\n"
        "<instance> is a CommaLab file, or a TNTP network whose name ends in _net.tntp;\n"
        "either may be gzipped (.gz). An option not listed here is a HiGHS option\n"
        "(--NAME VALUE below).\n"
        "\n"
        "Model:\n"
        "  --formulation path|tree  Decomposition (default: path; tree is the faster\n"
        "                           one on many commodities)\n"
        "  --trips PATH             TNTP trips file (default: the network's name with\n"
        "                           _trips in place of _net)\n"
        "  --coef X                 TNTP demand divisor (default: 0, the built-in value\n"
        "                           of the city the file is named after)\n"
        "\n"
        "Column generation:\n"
        "  --strategy S             pricer-light or pricer-heavy (default: pricer-light)\n"
        "  --max-iters N            Iteration limit (default: 10000)\n"
        "  --time-limit S           Wall-clock limit in seconds, checked once per\n"
        "                           iteration (default: 0, none)\n"
        "  --threads N              Pricing threads (default: 0, all hardware threads;\n"
        "                           1: serial)\n"
        "  --batch-size N           Sources priced per batch (default: 0, all of them,\n"
        "                           or partial pricing under pricer-heavy)\n"
        "  --col-age-limit N        Purge a column after more than N idle iterations\n"
        "                           (default: 5; 0: never; pricer-heavy never purges)\n"
        "  --row-inactivity N       Purge a capacity row after more than N iterations\n"
        "                           not binding (default: 5)\n"
        "  --neg-rc-tol X           Reduced cost a column needs to enter (default: -1e-3)\n"
        "  --bounded-pricing        Stop each source's search once the duals prove no\n"
        "                           improving column remains (default: off)\n"
        "\n"
        "LP backend:\n"
        "  --solver NAME            highs, copt, cuopt or mosek (default: highs); the\n"
        "                           last three only when built in\n"
        "  --copt-gpu-mode N        COPT barrier: 0 on the CPU, 1 or 2 on the GPU\n"
        "                           (default: 2)\n"
        "  --verbose-solver         The backend's own log, on stderr (default: off)\n"
        "  --NAME VALUE             Set HiGHS' option NAME, after mcfcg's own settings\n"
        "                           (--solver highs only), e.g. --presolve on or\n"
        "                           --ipm_optimality_tolerance 1e-8; one HiGHS does\n"
        "                           not know either is an error. --solver and\n"
        "                           --threads are mcfcg's, and run_crossover, which\n"
        "                           mcfcg sets itself, is refused. HiGHS' options:\n"
        "                           https://ergo-code.github.io/HiGHS/stable/options/definitions/\n"
        "  The environment variable MCFCG_HIGHS_SOLVER (simplex, ipm, hipo or pdlp)\n"
        "  picks the HiGHS method (default: hipo).\n"
        "\n"
        "Other modes:\n"
        "  --stats-only             Print the instance's sizes, cost scale and slack\n"
        "                           cost ceiling as CSV, and exit without solving\n"
        "  --write-mps PATH         Write the compact source-based LP as MPS (gzipped\n"
        "                           when PATH ends in .gz), and exit without solving\n"
        "  -h, --help               Print this help and exit\n"
        "  --version                Print the mcfcg_cli and HiGHS versions and exit\n"
        "\n"
        "Output: a CSV header and one row on stdout, with the columns\n"
        "  instance, formulation, iterations, columns, objective, lower_bound, optimal,\n"
        "  time, time_lp, time_pricing, time_separation (times in seconds).\n"
        "optimal is 1 when the objective is certified: a relative gap below 1e-4, or\n"
        "no column prices out. With optimal 0, objective is the best feasible value,\n"
        "else the lower bound, else -inf. The iteration log goes to stderr.\n"
        "\n"
        "Exit status: 0 after a run, optimal 0 included, also when an LP fails; 1 on a\n"
        "usage error, an invalid instance (one with a commodity that has no path,\n"
        "too), a failed --write-mps or a backend that cannot start, with no result\n"
        "row.\n",
        out);
}

// MCFCG_VERSION is CMakeLists.txt's project(VERSION), which
// test/python/version_test.py holds to CITATION.cff's, with `+ (<commit>)`
// off the release tag (cmake/Version.cmake); the HiGHS line is the
// version field of its [lp-config] banner.
static void print_version() {
    std::printf("mcfcg_cli %s\nHiGHS %s\n", MCFCG_VERSION, mcfcg::highs_version().c_str());
}

// Map a --solver name to params.solver_factory. Returns false (after printing a
// diagnostic) if the name is unknown or the requested backend was not compiled
// in. Extracted from main() so the argument-parsing loop stays within the
// clang-tidy cognitive-complexity budget — solver selection is its own concern.
static bool configure_solver(const std::string& solver, bool verbose_solver, int copt_gpu_mode,
                             const mcfcg::HighsOptions& highs_options, mcfcg::CGParams& params) {
    if (solver == "cuopt") {
#ifdef MCFCG_USE_CUOPT
        params.solver_factory = [verbose_solver] {
            return mcfcg::create_cuopt_solver(verbose_solver);
        };
#else
        std::fprintf(stderr, "cuOpt not available. Rebuild with -DMCFCG_USE_CUOPT=ON.\n");
        return false;
#endif
    } else if (solver == "copt") {
#ifdef MCFCG_USE_COPT
        params.solver_factory = [verbose_solver, copt_gpu_mode] {
            return mcfcg::create_copt_solver(verbose_solver, copt_gpu_mode);
        };
#else
        (void)copt_gpu_mode;
        std::fprintf(stderr, "COPT not available. Rebuild with -DMCFCG_USE_COPT=ON.\n");
        return false;
#endif
    } else if (solver == "mosek") {
#ifdef MCFCG_USE_MOSEK
        params.solver_factory = [verbose_solver] {
            return mcfcg::create_mosek_solver(verbose_solver);
        };
#else
        std::fprintf(stderr, "MOSEK not available. Rebuild with -DMCFCG_USE_MOSEK=ON.\n");
        return false;
#endif
    } else if (solver == "highs") {
        // Shared, not copied in: a lambda holding a vector has a move that
        // may throw (bugprone-exception-escape).
        auto options = std::make_shared<const mcfcg::HighsOptions>(highs_options);
        params.solver_factory = [verbose_solver, options] {
            return mcfcg::create_lp_solver(verbose_solver, *options);
        };
    } else {
        std::fprintf(stderr, "Unknown solver '%s'. Valid: highs, copt, cuopt, mosek\n",
                     solver.c_str());
        return false;
    }
    return true;
}

namespace {

// While alive, whatever the process writes to stdout goes to stderr. Stdout
// carries the result CSV alone, and the LP backends log there (HiGHS with
// --verbose-solver), each in its own way: redirecting the descriptor covers
// them all. Declare it before the solver it covers, so that one is destroyed
// first.
class StdoutToStderr {
public:
    StdoutToStderr() {
        std::fflush(stdout);
        _saved = dup(STDOUT_FILENO);
        if (_saved >= 0) {
            dup2(STDERR_FILENO, STDOUT_FILENO);
        }
    }
    ~StdoutToStderr() {
        if (_saved >= 0) {
            std::fflush(stdout);
            dup2(_saved, STDOUT_FILENO);
            close(_saved);
        }
    }
    StdoutToStderr(const StdoutToStderr&) = delete;
    StdoutToStderr& operator=(const StdoutToStderr&) = delete;
    StdoutToStderr(StdoutToStderr&&) = delete;
    StdoutToStderr& operator=(StdoutToStderr&&) = delete;

private:
    int _saved = -1;
};

// Numeric option values, parsed whole: junk, a trailing suffix or an
// out-of-range value is an error naming the option, where atoi/atof would
// silently read 0 (or wrap a negative into a huge uint32_t). Thrown, and
// reported by main's catch, so the dispatch below stays one line per option.
[[noreturn]] void bad_value(const char* flag, const char* text, const char* what) {
    throw std::invalid_argument(std::string("option '") + flag + "': '" + text + "' is not " +
                                what);
}

double parse_double(const char* flag, const char* text) {
    char* end = nullptr;
    errno = 0;
    const double value = std::strtod(text, &end);
    // ERANGE also flags underflow, where strtod returns a usable tiny value;
    // reject only overflow.
    if (end == text || *end != '\0' || (errno == ERANGE && std::isinf(value))) {
        bad_value(flag, text, "a finite number");
    }
    return value;
}

long long parse_integer(const char* flag, const char* text, long long lo, long long hi) {
    char* end = nullptr;
    errno = 0;
    const long long value = std::strtoll(text, &end, 10);
    if (end == text || *end != '\0' || errno == ERANGE || value < lo || value > hi) {
        bad_value(
            flag, text,
            ("an integer in [" + std::to_string(lo) + ", " + std::to_string(hi) + "]").c_str());
    }
    return value;
}

uint32_t parse_u32(const char* flag, const char* text) {
    return static_cast<uint32_t>(
        parse_integer(flag, text, 0, std::numeric_limits<uint32_t>::max()));
}

// mcfcg's options that take a value: the dispatch in run_cli, kept here only so
// that one in last position, missing its value, is told apart from a typo there.
constexpr std::array<std::string_view, 14> MCFCG_VALUE_OPTIONS = {
    "--formulation",    "--max-iters",  "--trips",      "--write-mps",     "--coef",
    "--threads",        "--batch-size", "--solver",     "--copt-gpu-mode", "--col-age-limit",
    "--row-inactivity", "--neg-rc-tol", "--time-limit", "--strategy"};

// An option in last position, with no value after it: one neither mcfcg nor
// HiGHS knows is reported as unknown (a typo of a value-less flag, as
// --bounded_pricing, lands here), any other as missing its value.
void report_missing_value(const char* flag) {
    const std::string_view text(flag);
    if (text.starts_with("--") && text.size() > 2 &&
        std::ranges::find(MCFCG_VALUE_OPTIONS, text) == MCFCG_VALUE_OPTIONS.end() &&
        mcfcg::check_highs_option(std::string(text.substr(2)), "") ==
            mcfcg::HighsOptionCheck::UnknownName) {
        std::fprintf(stderr,
                     "Unknown option '%s': neither mcfcg nor HiGHS has it (--help lists "
                     "mcfcg's).\n",
                     flag);
        return;
    }
    std::fprintf(stderr, "Option '%s' requires a value.\n", flag);
}

// An option mcfcg does not own, `--NAME VALUE`, is HiGHS' option NAME. It is
// checked here, before the instance is read, so a typo fails at once and
// names itself; false after printing why.
bool add_highs_option(const char* flag, const char* value, mcfcg::HighsOptions& options) {
    const std::string name(std::string_view(flag).substr(2));  // past the "--"
    switch (mcfcg::check_highs_option(name, value)) {
        case mcfcg::HighsOptionCheck::Ok:
            options.emplace_back(name, value);
            return true;
        case mcfcg::HighsOptionCheck::UnknownName:
            std::fprintf(stderr,
                         "Unknown option '%s': neither mcfcg nor HiGHS has it (--help lists "
                         "mcfcg's).\n",
                         flag);
            return false;
        case mcfcg::HighsOptionCheck::BadValue:
            std::fprintf(stderr, "HiGHS option '%s': '%s' is not a valid value.\n", flag, value);
            return false;
        case mcfcg::HighsOptionCheck::SetByMcfcg:
            std::fprintf(stderr, "HiGHS option '%s' cannot be set: mcfcg sets it on every solve.\n",
                         flag);
            return false;
    }
    return false;
}

// One flat argument-parsing dispatch followed by the solve it configures.
// The one part that was its own concern -- backend selection -- is already
// extracted as configure_solver above; splitting the rest would only pass
// the same dozen option locals between functions.
// NOLINTNEXTLINE(readability-function-cognitive-complexity)
int run_cli(int argc, char* argv[]) {
    if (argc < 2) {
        print_usage(stderr);
        return EXIT_FAILURE;
    }

    std::string instance_path;
    std::string formulation = "path";
    uint32_t max_iters = 10000;
    uint32_t num_threads = 0;
    uint32_t batch_size = 0;
    std::string solver = "highs";
    int copt_gpu_mode = -1;  // -1 = COPT default (GPU barrier, mode 2)
    std::string trips_path;
    std::string write_mps_path;
    double coef = 0.0;
    bool verbose_solver = false;
    bool stats_only = false;
    mcfcg::HighsOptions highs_options;
    mcfcg::CGParams params;

    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--help") == 0 || std::strcmp(argv[i], "-h") == 0) {
            print_usage(stdout);
            return EXIT_SUCCESS;
        }
        if (std::strcmp(argv[i], "--version") == 0) {
            print_version();
            return EXIT_SUCCESS;
        }
        if (std::strcmp(argv[i], "--verbose-solver") == 0) {
            verbose_solver = true;
            continue;
        }
        if (std::strcmp(argv[i], "--stats-only") == 0) {
            stats_only = true;
            continue;
        }
        // Value-less flags must be handled before the "requires a value" guard
        // below, which would otherwise reject them in trailing position.
        if (std::strcmp(argv[i], "--bounded-pricing") == 0) {
            params.bounded_pricing = true;
            continue;
        }
        if (i == 1) {
            instance_path = argv[i];
            continue;
        }
        if (i + 1 >= argc) {
            report_missing_value(argv[i]);
            return EXIT_FAILURE;
        }
        if (std::strcmp(argv[i], "--formulation") == 0) {
            formulation = argv[++i];
            if (formulation != "path" && formulation != "tree") {
                std::fprintf(stderr, "Unknown formulation: %s. Valid: path, tree\n",
                             formulation.c_str());
                return EXIT_FAILURE;
            }
        } else if (std::strcmp(argv[i], "--max-iters") == 0) {
            max_iters = parse_u32(argv[i], argv[i + 1]);
            ++i;
        } else if (std::strcmp(argv[i], "--trips") == 0) {
            trips_path = argv[++i];
        } else if (std::strcmp(argv[i], "--write-mps") == 0) {
            write_mps_path = argv[++i];
        } else if (std::strcmp(argv[i], "--coef") == 0) {
            coef = parse_double(argv[i], argv[i + 1]);
            ++i;
        } else if (std::strcmp(argv[i], "--threads") == 0) {
            num_threads = parse_u32(argv[i], argv[i + 1]);
            ++i;
        } else if (std::strcmp(argv[i], "--batch-size") == 0) {
            batch_size = parse_u32(argv[i], argv[i + 1]);
            ++i;
        } else if (std::strcmp(argv[i], "--solver") == 0) {
            solver = argv[++i];
        } else if (std::strcmp(argv[i], "--copt-gpu-mode") == 0) {
            // 0 (CPU), 1, 2 (GPU).
            copt_gpu_mode = static_cast<int>(parse_integer(argv[i], argv[i + 1], 0, 2));
            ++i;
        } else if (std::strcmp(argv[i], "--col-age-limit") == 0) {
            params.col_age_limit = parse_u32(argv[i], argv[i + 1]);
            ++i;
        } else if (std::strcmp(argv[i], "--row-inactivity") == 0) {
            params.row_inactivity_threshold = parse_u32(argv[i], argv[i + 1]);
            ++i;
        } else if (std::strcmp(argv[i], "--neg-rc-tol") == 0) {
            params.neg_rc_tol = parse_double(argv[i], argv[i + 1]);
            ++i;
        } else if (std::strcmp(argv[i], "--time-limit") == 0) {
            params.time_limit_seconds = parse_double(argv[i], argv[i + 1]);
            ++i;
        } else if (std::strcmp(argv[i], "--strategy") == 0) {
            std::string s = argv[++i];
            if (s == "pricer-heavy") {
                params.strategy = mcfcg::CGStrategy::PricerHeavy;
            } else if (s == "pricer-light") {
                params.strategy = mcfcg::CGStrategy::PricerLight;
            } else {
                std::fprintf(stderr, "Unknown strategy '%s'. Valid: pricer-light, pricer-heavy\n",
                             s.c_str());
                return EXIT_FAILURE;
            }
        } else if (std::strncmp(argv[i], "--", 2) == 0 && argv[i][2] != '\0') {
            if (!add_highs_option(argv[i], argv[i + 1], highs_options)) {
                return EXIT_FAILURE;
            }
            ++i;
        } else {
            std::fprintf(stderr, "Unknown option '%s'.\n", argv[i]);
            print_usage(stderr);
            return EXIT_FAILURE;
        }
    }

    // Before the instance is read, and before --write-mps exits, which never
    // configures a solver: a HiGHS option under another backend would else be
    // dropped without a word.
    if (!highs_options.empty() && solver != "highs") {
        std::fprintf(stderr, "Option '--%s' is a HiGHS option, and the solver is %s.\n",
                     highs_options.front().first.c_str(), solver.c_str());
        return EXIT_FAILURE;
    }

    mcfcg::Instance inst;

    if (is_tntp_net(instance_path)) {
        // TNTP format — auto-detect trips path and coefficient
        if (trips_path.empty()) {
            trips_path = tntp_trips_path(instance_path);
        }
        if (coef == 0.0) {
            auto city = tntp_city_name(instance_path);
            const auto* it = std::ranges::find(TNTP_COEFS, std::string_view(city),
                                               &std::pair<std::string_view, double>::first);
            if (it != TNTP_COEFS.end()) {
                coef = it->second;
            } else {
                std::fprintf(stderr, "Unknown TNTP city '%s' — use --coef\n", city.c_str());
                return EXIT_FAILURE;
            }
        }
        std::fprintf(stderr, "TNTP: net=%s trips=%s coef=%.1f\n", instance_path.c_str(),
                     trips_path.c_str(), coef);
        inst = mcfcg::read_tntp(instance_path, trips_path, coef);
    } else {
        inst = mcfcg::read_commalab(instance_path);
    }
    // Every mode below indexes by the endpoints, --write-mps unchecked.
    mcfcg::require_valid_endpoints(inst);
    mcfcg::require_valid_demands(inst);

    std::fprintf(stderr,
                 "Instance: %u vertices, %u arcs, %zu commodities, "
                 "%zu sources\n",
                 inst.graph.num_vertices(), inst.graph.num_arcs(), inst.commodities.size(),
                 inst.sources.size());

    // Echo the selected backend + formulation up front (the backend also prints
    // its own [lp-config] banner at construction once the solve starts).
    if (solver == "copt") {
        std::fprintf(stderr, "Solver: copt (gpu-mode %d), formulation: %s\n",
                     copt_gpu_mode < 0 ? 2 : copt_gpu_mode, formulation.c_str());
    } else {
        std::fprintf(stderr, "Solver: %s, formulation: %s\n", solver.c_str(), formulation.c_str());
    }

    // --stats-only short-circuits: report the instance cost scale and the
    // slack-cost ceiling (the headroom diagnostic) and exit before any solve.
    // Builds the chosen master via init() so the reported ceiling /
    // slack_cost_upper_bound come from the same code path a real solve uses
    // (single source of truth).  The master is built with the SELECTED backend
    // so slack_cost_ceiling reflects that backend's LPSolver::max_slack_cost
    // (e.g. 1e9 for MOSEK/COPT vs 1e7 for HiGHS).  init() only adds rows/cols —
    // it never optimizes — but creating a non-HiGHS backend still needs its
    // license/GPU; the default (HiGHS) needs neither.
    if (stats_only) {
        if (!configure_solver(solver, verbose_solver, copt_gpu_mode, highs_options, params)) {
            return EXIT_FAILURE;
        }
        double sum_arc_costs = 0.0;
        double max_arc = 0.0;
        for (uint32_t a : inst.graph.arcs()) {
            double c = inst.cost[a];
            sum_arc_costs += c;
            max_arc = std::max(max_arc, c);
        }
        double max_src_demand_sum = 0.0;
        double total_demand = 0.0;
        for (const auto& src : inst.sources) {
            double sum = 0.0;
            for (uint32_t k : src.commodity_indices) {
                sum += inst.commodities[k].demand;
            }
            max_src_demand_sum = std::max(max_src_demand_sum, sum);
            total_demand += sum;
        }
        double ub_val = 0.0;
        double ceiling = 0.0;
        mcfcg::SlackMode mode = mcfcg::SlackMode::CommodityRows;
        if (formulation == "tree") {
            const StdoutToStderr backend_log;
            mcfcg::TreeMaster master;
            master.init(inst, params.solver_factory(), nullptr, /*warm_start=*/true);
            ub_val = master.slack_cost_upper_bound_value();
            ceiling = master.slack_cost_ceiling();
            mode = master.slack_mode();
        } else {
            const StdoutToStderr backend_log;
            mcfcg::PathMaster master;
            master.init(inst, params.solver_factory(), nullptr, /*warm_start=*/true);
            ub_val = master.slack_cost_upper_bound_value();
            ceiling = master.slack_cost_ceiling();
            mode = master.slack_mode();
        }
        // Compact source LP dimensions come from source_lp_size, which sizes the
        // model without building it — so these columns are reported even for the
        // instances --write-mps refuses as too large, which is exactly where a
        // hand-derived formula would otherwise have to be trusted.
        const mcfcg::SourceLPSize slp_size = mcfcg::source_lp_size(inst);
        std::printf(
            "instance,formulation,vertices,arcs,capacitated_arcs,self_loop_arcs,"
            "commodities,sources,max_arc_cost,"
            "sum_arc_costs,max_src_demand_sum,total_demand,slack_cost_upper_bound,"
            "slack_cost_ceiling,slack_mode,source_lp_cols,source_lp_rows,source_lp_nnz\n");
        std::printf("%s,%s,%u,%u,%u,%u,%zu,%zu,%.6g,%.6g,%.6g,%.6g,%.6g,%.6g,%s,%llu,%llu,%llu\n",
                    instance_path.c_str(), formulation.c_str(), inst.graph.num_vertices(),
                    inst.graph.num_arcs(), slp_size.capacitated_arcs, slp_size.self_loop_arcs,
                    inst.commodities.size(), inst.sources.size(), max_arc, sum_arc_costs,
                    max_src_demand_sum, total_demand, ub_val, ceiling,
                    mode == mcfcg::SlackMode::EdgeRows ? "EdgeRows" : "CommodityRows",
                    static_cast<unsigned long long>(slp_size.cols),
                    static_cast<unsigned long long>(slp_size.rows),
                    static_cast<unsigned long long>(slp_size.nnz));
        return EXIT_SUCCESS;
    }

    // --write-mps short-circuits: emit the compact source-based LP and exit
    // without configuring a solver or running column generation.
    if (!write_mps_path.empty()) {
        if (!mcfcg::write_source_mps(inst, write_mps_path)) {
            std::fprintf(stderr, "Failed to write MPS to %s\n", write_mps_path.c_str());
            return EXIT_FAILURE;
        }
        std::fprintf(stderr, "Wrote compact source LP to %s\n", write_mps_path.c_str());
        return EXIT_SUCCESS;
    }

    uint32_t effective_threads =
        num_threads == 0 ? std::max(1U, std::thread::hardware_concurrency()) : num_threads;
    std::fprintf(stderr, "Pricing threads: %u%s\n", effective_threads,
                 num_threads == 0 ? " (auto)" : "");

    // Print the slack-placement selection in the preamble (before LP
    // backend init chatter).  Single source of truth is select_slack_mode
    // in master_base.h — MasterBase::init calls the same helper.
    uint32_t num_capped_arcs = mcfcg::count_capacitated_arcs(inst);
    auto num_structural_rows = static_cast<uint32_t>(
        formulation == "tree" ? inst.sources.size() : inst.commodities.size());
    mcfcg::SlackMode chosen_mode = mcfcg::select_slack_mode(num_capped_arcs, num_structural_rows);
    std::fprintf(stderr, "Slack mode: %s (struct=%u, capped_arcs=%u)\n",
                 chosen_mode == mcfcg::SlackMode::EdgeRows ? "EdgeRows" : "CommodityRows",
                 num_structural_rows, num_capped_arcs);

    params.max_iterations = max_iters;
    params.num_threads = num_threads;
    params.pricing_batch_size = batch_size;
    params.verbosity = mcfcg::Verbosity::Iteration;

    if (!configure_solver(solver, verbose_solver, copt_gpu_mode, highs_options, params)) {
        return EXIT_FAILURE;
    }

    auto start = std::chrono::steady_clock::now();
    mcfcg::CGResult result;

    {
        const StdoutToStderr backend_log;
        result = formulation == "tree" ? mcfcg::solve_tree_cg(inst, params)
                                       : mcfcg::solve_path_cg(inst, params);
    }

    auto end = std::chrono::steady_clock::now();
    double elapsed = std::chrono::duration<double>(end - start).count();

    // Provenance for the bounded-pricing evaluation (gh #41): a wall-clock
    // difference means nothing without the fire rate behind it.  Printed in
    // both arms — `priced` is the total pricing work the run did, and comparing
    // it on vs off is what separates "the bound saved search" from "the bound
    // changed how many sources get priced".  stderr, next to the other
    // one-line banners, so the stdout CSV contract is untouched.
    double fire_rate = result.priced_sources > 0
                           ? 100.0 * static_cast<double>(result.bounded_sources) /
                                 static_cast<double>(result.priced_sources)
                           : 0.0;
    std::fprintf(stderr, "[bounded-pricing] enabled=%d fired=%llu priced=%llu rate=%.1f%%\n",
                 params.bounded_pricing ? 1 : 0,
                 static_cast<unsigned long long>(result.bounded_sources),
                 static_cast<unsigned long long>(result.priced_sources), fire_rate);

    // CSV output.  lower_bound is empty when LB tracking never fired
    // (best_lb stayed at -INF) so downstream parsers don't have to
    // handle "-inf" literals — empty cell reads as NaN in pandas.
    std::printf(
        "instance,formulation,iterations,columns,objective,lower_bound,"
        "optimal,time,time_lp,time_pricing,time_separation\n");
    if (std::isfinite(result.lower_bound)) {
        std::printf("%s,%s,%u,%u,%.6f,%.6f,%d,%.3f,%.3f,%.3f,%.3f\n", instance_path.c_str(),
                    formulation.c_str(), result.iterations, result.total_columns, result.objective,
                    result.lower_bound, result.optimal ? 1 : 0, elapsed, result.time_lp,
                    result.time_pricing, result.time_separation);
    } else {
        std::printf("%s,%s,%u,%u,%.6f,,%d,%.3f,%.3f,%.3f,%.3f\n", instance_path.c_str(),
                    formulation.c_str(), result.iterations, result.total_columns, result.objective,
                    result.optimal ? 1 : 0, elapsed, result.time_lp, result.time_pricing,
                    result.time_separation);
    }

    return EXIT_SUCCESS;
}

}  // namespace

int main(int argc, char* argv[]) {
    // MasterBase::init and the instance readers throw; without this a bad
    // instance path aborts via std::terminate with no message.
    try {
        return run_cli(argc, argv);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return EXIT_FAILURE;
    }
}
