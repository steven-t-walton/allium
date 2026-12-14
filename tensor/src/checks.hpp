#pragma once
/**
 * Check helpers for the standalone tensor sweep example (exe/tensor_sweep.cpp) and
 * the unit check of the sweep (test/test_tensor_sweep.cpp).
 *
 *   pass_or_fail(ok, value, tol)   records |value| < tol, printing the expression
 *   pass_or_fail_bool(ok, cond)    records a boolean condition, printing it
 *   final_check(ok)                exit code: 0 if every check passed, else 1
 *
 * ok accumulates the result of all checks. Environment variables: FAIL_IMMEDIATELY
 * (any nonempty value) stops the program at the first failed check; FAIL_NEVER makes every
 * check, and final_check, report success (for timing runs).
 */
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <sstream>
#include <string>

namespace tensor_sweep::checks
{

// true if the environment variable name is set to a nonempty value
inline bool EnvSet(const char *name)
{
  const char *v = std::getenv(name);
  return v != nullptr and *v != '\0';
}

// record one check: print it, fold it into ok, and stop on failure if requested
// (FAIL_IMMEDIATELY: message on stderr, exit code 1). what is the printed text;
// with FAIL_NEVER the check is recorded as passed
inline void Record(bool &ok, bool passed, const std::string &what)
{
  if (EnvSet("FAIL_NEVER")) passed = true;
  std::cout << " check " << what << ": " << (passed ? "pass" : "FAIL") << std::endl;
  ok = ok and passed;
  if (not passed and EnvSet("FAIL_IMMEDIATELY")) {
    std::cerr << "check failed: " << what << std::endl;
    std::exit(1);
  }
}

// record |value| < tol, printing the checked expression and both numbers
// (expr: the source text of the value, supplied by pass_or_fail; a NaN value fails)
inline void Below(bool &ok, double value, double tol, const char *expr)
{
  std::ostringstream s;
  s << expr << " = " << std::scientific << value << " < " << tol;
  Record(ok, std::abs(value) < tol, s.str());
}

// exit code of the program: 0 if all checks passed (always 0 with FAIL_NEVER)
inline int Exit(bool ok)
{
  return (ok or EnvSet("FAIL_NEVER")) ? 0 : 1;
}

} // namespace tensor_sweep::checks

// the macros only add the text of the checked expression (#expr)
#define pass_or_fail(ok, value, tol) tensor_sweep::checks::Below(ok, double(value), double(tol), #value)
#define pass_or_fail_bool(ok, cond) tensor_sweep::checks::Record(ok, static_cast<bool>(cond), #cond)
#define final_check(ok) tensor_sweep::checks::Exit(ok)
