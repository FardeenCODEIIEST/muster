#include "muster/json.hpp"

#include <charconv>
#include <cmath>
#include <cstdio>

namespace muster::json {
namespace {

const Value& null_value() {
  static const Value v;
  return v;
}

// Nesting limit. Deeply nested input is either a bug or an attack; either way
// the recursive descent parser must not blow the stack.
constexpr int kMaxDepth = 64;

void encode_utf8(uint32_t cp, std::string& out) {
  if (cp <= 0x7F) {
    out += static_cast<char>(cp);
  } else if (cp <= 0x7FF) {
    out += static_cast<char>(0xC0 | (cp >> 6));
    out += static_cast<char>(0x80 | (cp & 0x3F));
  } else if (cp <= 0xFFFF) {
    out += static_cast<char>(0xE0 | (cp >> 12));
    out += static_cast<char>(0x80 | ((cp >> 6) & 0x3F));
    out += static_cast<char>(0x80 | (cp & 0x3F));
  } else {
    out += static_cast<char>(0xF0 | (cp >> 18));
    out += static_cast<char>(0x80 | ((cp >> 12) & 0x3F));
    out += static_cast<char>(0x80 | ((cp >> 6) & 0x3F));
    out += static_cast<char>(0x80 | (cp & 0x3F));
  }
}

class Parser {
 public:
  Parser(std::string_view t, std::string* err) : t_(t), err_(err) {}

  std::optional<Value> run() {
    skip_ws();
    auto v = parse_value(0);
    if (!v) return std::nullopt;
    skip_ws();
    if (pos_ != t_.size()) return fail("trailing characters after top-level value");
    return v;
  }

 private:
  std::string_view t_;
  std::string* err_;
  std::size_t pos_ = 0;

  std::nullopt_t fail(const std::string& msg) {
    if (err_ && err_->empty()) {
      *err_ = msg + " at offset " + std::to_string(pos_);
    }
    return std::nullopt;
  }

  bool eof() const { return pos_ >= t_.size(); }
  char peek() const { return t_[pos_]; }

  void skip_ws() {
    while (!eof()) {
      char c = peek();
      if (c == ' ' || c == '\t' || c == '\n' || c == '\r') {
        ++pos_;
      } else {
        break;
      }
    }
  }

  bool literal(std::string_view lit) {
    if (t_.substr(pos_, lit.size()) != lit) return false;
    pos_ += lit.size();
    return true;
  }

  std::optional<Value> parse_value(int depth) {
    if (depth > kMaxDepth) return fail("nesting too deep");
    if (eof()) return fail("unexpected end of input");
    switch (peek()) {
      case 'n':
        if (!literal("null")) return fail("invalid literal");
        return Value{};
      case 't':
        if (!literal("true")) return fail("invalid literal");
        return Value{true};
      case 'f':
        if (!literal("false")) return fail("invalid literal");
        return Value{false};
      case '"': {
        auto s = parse_string();
        if (!s) return std::nullopt;
        return Value{std::move(*s)};
      }
      case '[':
        return parse_array(depth);
      case '{':
        return parse_object(depth);
      default:
        return parse_number();
    }
  }

  std::optional<std::string> parse_string() {
    if (eof() || peek() != '"') return fail("expected string");
    ++pos_;
    std::string out;
    while (true) {
      if (eof()) return fail("unterminated string");
      char c = t_[pos_++];
      if (c == '"') return out;
      if (c != '\\') {
        out += c;
        continue;
      }
      if (eof()) return fail("unterminated escape");
      char e = t_[pos_++];
      switch (e) {
        case '"': out += '"'; break;
        case '\\': out += '\\'; break;
        case '/': out += '/'; break;
        case 'b': out += '\b'; break;
        case 'f': out += '\f'; break;
        case 'n': out += '\n'; break;
        case 'r': out += '\r'; break;
        case 't': out += '\t'; break;
        case 'u': {
          auto cp = parse_hex4();
          if (!cp) return std::nullopt;
          uint32_t code = *cp;
          // Reassemble a surrogate pair into one code point.
          if (code >= 0xD800 && code <= 0xDBFF && t_.substr(pos_, 2) == "\\u") {
            pos_ += 2;
            auto lo = parse_hex4();
            if (!lo) return std::nullopt;
            if (*lo >= 0xDC00 && *lo <= 0xDFFF) {
              code = 0x10000 + ((code - 0xD800) << 10) + (*lo - 0xDC00);
            } else {
              encode_utf8(code, out);
              code = *lo;
            }
          }
          encode_utf8(code, out);
          break;
        }
        default:
          return fail("invalid escape");
      }
    }
  }

  std::optional<uint32_t> parse_hex4() {
    if (pos_ + 4 > t_.size()) return fail("truncated \\u escape");
    uint32_t v = 0;
    for (int i = 0; i < 4; ++i) {
      char c = t_[pos_++];
      v <<= 4;
      if (c >= '0' && c <= '9') v |= static_cast<uint32_t>(c - '0');
      else if (c >= 'a' && c <= 'f') v |= static_cast<uint32_t>(c - 'a' + 10);
      else if (c >= 'A' && c <= 'F') v |= static_cast<uint32_t>(c - 'A' + 10);
      else return fail("invalid hex digit");
    }
    return v;
  }

  std::optional<Value> parse_number() {
    std::size_t start = pos_;
    if (!eof() && peek() == '-') ++pos_;
    while (!eof() && ((peek() >= '0' && peek() <= '9') || peek() == '.' ||
                      peek() == 'e' || peek() == 'E' || peek() == '+' || peek() == '-')) {
      ++pos_;
    }
    if (start == pos_) return fail("expected value");
    double d = 0;
    auto sv = t_.substr(start, pos_ - start);
    auto res = std::from_chars(sv.data(), sv.data() + sv.size(), d);
    if (res.ec != std::errc{} || res.ptr != sv.data() + sv.size()) {
      return fail("malformed number");
    }
    return Value{d};
  }

  std::optional<Value> parse_array(int depth) {
    ++pos_;  // consume '['
    Array arr;
    skip_ws();
    if (!eof() && peek() == ']') {
      ++pos_;
      return Value{std::move(arr)};
    }
    while (true) {
      skip_ws();
      auto v = parse_value(depth + 1);
      if (!v) return std::nullopt;
      arr.push_back(std::move(*v));
      skip_ws();
      if (eof()) return fail("unterminated array");
      if (peek() == ',') {
        ++pos_;
        continue;
      }
      if (peek() == ']') {
        ++pos_;
        return Value{std::move(arr)};
      }
      return fail("expected ',' or ']'");
    }
  }

  std::optional<Value> parse_object(int depth) {
    ++pos_;  // consume '{'
    Object obj;
    skip_ws();
    if (!eof() && peek() == '}') {
      ++pos_;
      return Value{std::move(obj)};
    }
    while (true) {
      skip_ws();
      auto k = parse_string();
      if (!k) return std::nullopt;
      skip_ws();
      if (eof() || peek() != ':') return fail("expected ':'");
      ++pos_;
      skip_ws();
      auto v = parse_value(depth + 1);
      if (!v) return std::nullopt;
      obj.push_back(Member{std::move(*k), std::move(*v)});
      skip_ws();
      if (eof()) return fail("unterminated object");
      if (peek() == ',') {
        ++pos_;
        continue;
      }
      if (peek() == '}') {
        ++pos_;
        return Value{std::move(obj)};
      }
      return fail("expected ',' or '}'");
    }
  }
};

void escape_into(std::string_view s, std::string& out) {
  out += '"';
  for (char c : s) {
    switch (c) {
      case '"': out += "\\\""; break;
      case '\\': out += "\\\\"; break;
      case '\n': out += "\\n"; break;
      case '\r': out += "\\r"; break;
      case '\t': out += "\\t"; break;
      case '\b': out += "\\b"; break;
      case '\f': out += "\\f"; break;
      default:
        if (static_cast<unsigned char>(c) < 0x20) {
          char buf[8];
          std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned char>(c));
          out += buf;
        } else {
          out += c;
        }
    }
  }
  out += '"';
}

void number_into(double d, std::string& out) {
  if (!std::isfinite(d)) {
    out += "null";  // JSON has no NaN or infinity
    return;
  }
  // Integral values print without a decimal point, which keeps IDs and
  // timestamps readable in the WAL.
  if (d == std::floor(d) && std::fabs(d) < 9007199254740992.0) {
    out += std::to_string(static_cast<int64_t>(d));
    return;
  }
  char buf[40];
  std::snprintf(buf, sizeof(buf), "%.17g", d);
  out += buf;
}

}  // namespace

bool Value::as_bool(bool def) const {
  if (auto* p = std::get_if<bool>(&v_)) return *p;
  return def;
}

double Value::as_double(double def) const {
  if (auto* p = std::get_if<double>(&v_)) return *p;
  return def;
}

int64_t Value::as_int(int64_t def) const {
  if (auto* p = std::get_if<double>(&v_)) return static_cast<int64_t>(*p);
  return def;
}

std::string Value::as_string(std::string def) const {
  if (auto* p = std::get_if<std::string>(&v_)) return *p;
  return def;
}

const Value& Value::operator[](std::string_view key) const {
  if (auto* obj = std::get_if<Object>(&v_)) {
    for (const auto& m : *obj) {
      if (m.key == key) return m.value;
    }
  }
  return null_value();
}

bool Value::contains(std::string_view key) const {
  if (auto* obj = std::get_if<Object>(&v_)) {
    for (const auto& m : *obj) {
      if (m.key == key) return true;
    }
  }
  return false;
}

void Value::set(std::string key, Value v) {
  if (!is_object()) v_ = Object{};
  auto& obj = std::get<Object>(v_);
  for (auto& m : obj) {
    if (m.key == key) {
      m.value = std::move(v);
      return;
    }
  }
  obj.push_back(Member{std::move(key), std::move(v)});
}

void Value::erase(std::string_view key) {
  auto* obj = std::get_if<Object>(&v_);
  if (!obj) return;
  for (auto it = obj->begin(); it != obj->end(); ++it) {
    if (it->key == key) {
      obj->erase(it);
      return;
    }
  }
}

void Value::push(Value v) {
  if (!is_array()) v_ = Array{};
  std::get<Array>(v_).push_back(std::move(v));
}

std::size_t Value::size() const {
  if (auto* a = std::get_if<Array>(&v_)) return a->size();
  if (auto* o = std::get_if<Object>(&v_)) return o->size();
  return 0;
}

const Value& Value::at(std::size_t i) const {
  if (auto* a = std::get_if<Array>(&v_); a && i < a->size()) return (*a)[i];
  return null_value();
}

std::string Value::dump(int indent) const {
  std::string out;
  dump_to(out, indent, 0);
  return out;
}

void Value::dump_to(std::string& out, int indent, int depth) const {
  const bool pretty = indent >= 0;
  auto newline = [&](int d) {
    if (!pretty) return;
    out += '\n';
    out.append(static_cast<std::size_t>(indent * d), ' ');
  };

  switch (v_.index()) {
    case 0:
      out += "null";
      break;
    case 1:
      out += std::get<bool>(v_) ? "true" : "false";
      break;
    case 2:
      number_into(std::get<double>(v_), out);
      break;
    case 3:
      escape_into(std::get<std::string>(v_), out);
      break;
    case 4: {
      const auto& arr = std::get<Array>(v_);
      if (arr.empty()) {
        out += "[]";
        break;
      }
      out += '[';
      for (std::size_t i = 0; i < arr.size(); ++i) {
        if (i) out += ',';
        newline(depth + 1);
        arr[i].dump_to(out, indent, depth + 1);
      }
      newline(depth);
      out += ']';
      break;
    }
    default: {
      const auto& obj = std::get<Object>(v_);
      if (obj.empty()) {
        out += "{}";
        break;
      }
      out += '{';
      for (std::size_t i = 0; i < obj.size(); ++i) {
        if (i) out += ',';
        newline(depth + 1);
        escape_into(obj[i].key, out);
        out += ':';
        if (pretty) out += ' ';
        obj[i].value.dump_to(out, indent, depth + 1);
      }
      newline(depth);
      out += '}';
      break;
    }
  }
}

std::optional<Value> parse(std::string_view text, std::string* err) {
  if (err) err->clear();
  Parser p(text, err);
  return p.run();
}

}  // namespace muster::json
