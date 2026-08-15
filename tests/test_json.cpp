#include "harness.hpp"
#include "muster/json.hpp"

using namespace muster;

TEST(json, roundtrip_scalars) {
  json::Value v = json::Value::object();
  v.set("s", json::Value("hello"));
  v.set("n", json::Value(static_cast<int64_t>(42)));
  v.set("f", json::Value(1.5));
  v.set("b", json::Value(true));
  v.set("nul", json::Value{});

  auto parsed = json::parse(v.dump());
  REQUIRE(parsed.has_value());
  CHECK_EQ((*parsed)["s"].as_string(), std::string("hello"));
  CHECK_EQ((*parsed)["n"].as_int(), 42);
  CHECK_EQ((*parsed)["f"].as_double(), 1.5);
  CHECK((*parsed)["b"].as_bool());
  CHECK((*parsed)["nul"].is_null());
}

TEST(json, integers_do_not_get_a_decimal_point) {
  // The WAL is read by humans when something has gone wrong, so ids and
  // timestamps must not render as 1.7723484e+12.
  json::Value v = json::Value(static_cast<int64_t>(1772348400000));
  CHECK_EQ(v.dump(), std::string("1772348400000"));
}

TEST(json, escapes_survive_a_roundtrip) {
  const std::string nasty = "quote\" backslash\\ newline\n tab\t control\x01 end";
  json::Value v = json::Value::object();
  v.set("k", json::Value(nasty));
  auto parsed = json::parse(v.dump());
  REQUIRE(parsed.has_value());
  CHECK_EQ((*parsed)["k"].as_string(), nasty);
}

TEST(json, decodes_unicode_escapes_and_surrogate_pairs) {
  auto v = json::parse(R"({"a":"é","b":"😀"})");
  REQUIRE(v.has_value());
  CHECK_EQ((*v)["a"].as_string(), std::string("\xc3\xa9"));            // é
  CHECK_EQ((*v)["b"].as_string(), std::string("\xf0\x9f\x98\x80"));    // grinning face
}

TEST(json, arrays_and_nesting) {
  auto v = json::parse(R"({"a":[1,2,{"b":[3]}]})");
  REQUIRE(v.has_value());
  CHECK_EQ((*v)["a"].size(), std::size_t(3));
  CHECK_EQ((*v)["a"].at(0).as_int(), 1);
  CHECK_EQ((*v)["a"].at(2)["b"].at(0).as_int(), 3);
}

TEST(json, missing_keys_read_as_null_without_faulting) {
  auto v = json::parse(R"({"a":1})");
  REQUIRE(v.has_value());
  // Chained reads through absent keys must not crash: recovering a WAL written
  // by an older build depends on this.
  CHECK((*v)["nope"].is_null());
  CHECK_EQ((*v)["nope"]["deeper"].as_int(7), 7);
  CHECK_EQ((*v)["nope"].as_string("fallback"), std::string("fallback"));
}

TEST(json, rejects_malformed_input) {
  const char* bad[] = {
      "{",  "{\"a\"}", "{\"a\":}", "[1,]", "tru", "\"unterminated",
      "{\"a\":1}trailing", "[1 2]", "",
  };
  for (const char* s : bad) {
    std::string err;
    auto v = json::parse(s, &err);
    CHECK(!v.has_value());
    CHECK(!err.empty());
  }
}

TEST(json, rejects_pathological_nesting) {
  // Deeply nested input is a bug or an attack; either way the recursive
  // descent parser must refuse rather than exhaust the stack.
  std::string deep(2000, '[');
  auto v = json::parse(deep);
  CHECK(!v.has_value());
}

TEST(json, object_keys_keep_insertion_order) {
  json::Value v = json::Value::object();
  v.set("z", json::Value(1));
  v.set("a", json::Value(2));
  v.set("m", json::Value(3));
  CHECK_EQ(v.dump(), std::string(R"({"z":1,"a":2,"m":3})"));
}

TEST(json, set_overwrites_in_place) {
  json::Value v = json::Value::object();
  v.set("a", json::Value(1));
  v.set("b", json::Value(2));
  v.set("a", json::Value(9));
  CHECK_EQ(v.size(), std::size_t(2));
  CHECK_EQ(v["a"].as_int(), 9);
  CHECK_EQ(v.dump(), std::string(R"({"a":9,"b":2})"));
}
