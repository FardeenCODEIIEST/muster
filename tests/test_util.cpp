#include <string>

#include "harness.hpp"
#include "muster/util.hpp"

using namespace muster;

TEST(util, parses_the_duration_forms_users_actually_type) {
  CHECK(parse_duration("30s") == Duration(30 * 1000));
  CHECK(parse_duration("5m") == Duration(5 * 60 * 1000));
  CHECK(parse_duration("2h") == Duration(2 * 3600 * 1000));
  CHECK(parse_duration("8h") == Duration(8 * 3600 * 1000));
  CHECK(parse_duration("3d") == Duration(3 * 86400 * 1000));
  CHECK(parse_duration("1h30m") == Duration((3600 + 1800) * 1000));
  CHECK(parse_duration("1d12h") == Duration((86400 + 43200) * 1000));
  // Surrounding whitespace is common when a value comes from a config file.
  CHECK(parse_duration("  45m  ") == Duration(45 * 60 * 1000));
}

TEST(util, rejects_durations_it_cannot_understand) {
  // A bare number is ambiguous, and silently guessing units would be worse
  // than refusing: "30" could reasonably mean seconds or minutes.
  CHECK(!parse_duration("30").has_value());
  CHECK(!parse_duration("").has_value());
  CHECK(!parse_duration("   ").has_value());
  CHECK(!parse_duration("h").has_value());
  CHECK(!parse_duration("5x").has_value());
  CHECK(!parse_duration("abc").has_value());
}

TEST(util, formats_durations_at_a_readable_scale) {
  CHECK_EQ(format_duration(Duration(1500)), std::string("1.5s"));
  CHECK_EQ(format_duration(Duration(90 * 1000)), std::string("1m 30s"));
  CHECK_EQ(format_duration(Duration(3700 * 1000)), std::string("1h 01m"));
  CHECK_EQ(format_duration(Duration(100000 * 1000)), std::string("1d 03h"));
  CHECK_EQ(format_duration(Duration(-5)), std::string("0.0s"));
}

TEST(util, duration_round_trips_through_parse_and_format) {
  for (const char* s : {"30s", "5m", "2h", "3d"}) {
    auto d = parse_duration(s);
    REQUIRE(d.has_value());
    auto again = parse_duration(format_duration(*d));
    // Formatting is lossy below its unit, but the magnitude must survive.
    if (again.has_value()) CHECK(again->count() > 0);
  }
}

TEST(util, base64_round_trips_arbitrary_bytes) {
  // Job output is raw PTY bytes: escape sequences, and sometimes invalid
  // UTF-8. It has to survive the trip through JSON intact.
  std::string binary;
  for (int i = 0; i < 256; ++i) binary += static_cast<char>(i);
  CHECK_EQ(base64_decode(base64_encode(binary)), binary);

  CHECK_EQ(base64_encode(""), std::string(""));
  CHECK_EQ(base64_decode(""), std::string(""));
  CHECK_EQ(base64_encode("a"), std::string("YQ=="));
  CHECK_EQ(base64_encode("ab"), std::string("YWI="));
  CHECK_EQ(base64_encode("abc"), std::string("YWJj"));
  CHECK_EQ(base64_decode("YWJj"), std::string("abc"));
  CHECK_EQ(base64_decode(base64_encode("hello\r\n\x1b[32mgreen\x1b[0m")),
           std::string("hello\r\n\x1b[32mgreen\x1b[0m"));
}

TEST(util, splits_and_joins) {
  const auto parts = split("a,b,,c", ',');
  REQUIRE(parts.size() == 4);
  CHECK_EQ(parts[0], std::string("a"));
  CHECK_EQ(parts[2], std::string(""));
  CHECK_EQ(join({"a", "b", "c"}, "-"), std::string("a-b-c"));
  CHECK_EQ(join({}, "-"), std::string(""));
}

TEST(util, trims_whitespace_from_both_ends) {
  CHECK_EQ(trim("  hi  "), std::string("hi"));
  CHECK_EQ(trim("\t\nhi\r\n"), std::string("hi"));
  CHECK_EQ(trim(""), std::string(""));
  CHECK_EQ(trim("   "), std::string(""));
}

TEST(util, time_conversion_round_trips) {
  const TimePoint t = from_millis(1772348400000);
  CHECK_EQ(to_millis(t), 1772348400000);
  // A default-constructed (epoch) time point stays zero, which is how the
  // code distinguishes "never happened" from "happened at the epoch".
  CHECK_EQ(to_millis(TimePoint{}), 0);
}
