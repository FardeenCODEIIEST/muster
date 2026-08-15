// A small, dependency-free JSON value type.
//
// Muster speaks JSON on three surfaces — the write-ahead log, the unix-socket
// RPC, and the dashboard's HTTP API — so it needs a parser. It does not need
// somebody else's parser: this is ~350 lines and keeps the "no dependencies"
// promise that is most of the argument for using this over Slurm.
#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

namespace muster::json {

class Value;
struct Member;

using Array = std::vector<Value>;
using Object = std::vector<Member>;  // insertion-ordered, so output is stable

class Value {
 public:
  Value() = default;
  Value(bool b) : v_(b) {}
  Value(double d) : v_(d) {}
  Value(int64_t i) : v_(static_cast<double>(i)) {}
  Value(int i) : v_(static_cast<double>(i)) {}
  Value(unsigned long long i) : v_(static_cast<double>(i)) {}
  Value(const char* s) : v_(std::string(s)) {}
  Value(std::string s) : v_(std::move(s)) {}
  Value(Array a) : v_(std::move(a)) {}
  Value(Object o) : v_(std::move(o)) {}

  bool is_null() const { return v_.index() == 0; }
  bool is_bool() const { return std::holds_alternative<bool>(v_); }
  bool is_number() const { return std::holds_alternative<double>(v_); }
  bool is_string() const { return std::holds_alternative<std::string>(v_); }
  bool is_array() const { return std::holds_alternative<Array>(v_); }
  bool is_object() const { return std::holds_alternative<Object>(v_); }

  // Reads are forgiving: a missing or wrong-typed field yields the default
  // rather than throwing. Recovering a WAL written by an older build should
  // degrade, not abort.
  bool as_bool(bool def = false) const;
  double as_double(double def = 0.0) const;
  int64_t as_int(int64_t def = 0) const;
  std::string as_string(std::string def = {}) const;

  const Array* as_array() const { return std::get_if<Array>(&v_); }
  const Object* as_object() const { return std::get_if<Object>(&v_); }

  // Object access. Returns a shared null Value when the key is absent, so
  // chained reads like v["a"]["b"].as_int() never fault.
  const Value& operator[](std::string_view key) const;
  bool contains(std::string_view key) const;
  void set(std::string key, Value v);
  void erase(std::string_view key);

  // Array access.
  void push(Value v);
  std::size_t size() const;
  const Value& at(std::size_t i) const;

  std::string dump(int indent = -1) const;

  static Value object() { return Value(Object{}); }
  static Value array() { return Value(Array{}); }

 private:
  void dump_to(std::string& out, int indent, int depth) const;

  std::variant<std::monostate, bool, double, std::string, Array, Object> v_;
};

struct Member {
  std::string key;
  Value value;
};

// parse returns nullopt on malformed input, writing a human-readable reason to
// err when it is non-null.
std::optional<Value> parse(std::string_view text, std::string* err = nullptr);

}  // namespace muster::json
