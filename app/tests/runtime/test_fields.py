import pytest

from imago.fields import bool_field, identifier_field, int_field, number_field, seed_field, text_field


class Invalid(ValueError):
    pass


def test_text_fields_trim_and_bound_their_value():
    assert text_field("  a name ", "name", 10, error=Invalid) == "a name"
    assert text_field(" ", "note", error=Invalid, allow_empty=True) == ""
    for value, message in (
        (3, "name must be a string"),
        ("   ", "name must not be empty"),
        ("x" * 11, "name must be at most 10 characters"),
        ("bad \ud800", "name must contain valid Unicode"),
    ):
        with pytest.raises(Invalid, match=message):
            text_field(value, "name", 10, error=Invalid)


def test_number_fields_are_finite_and_within_their_bounds():
    assert number_field(1, "strength", (0.0, 1.0)) == 1.0
    for value in (True, "0.5", float("nan"), -0.1, 1.5):
        with pytest.raises(ValueError, match="strength must be between 0 and 1"):
            number_field(value, "strength", (0.0, 1.0))


def test_unbounded_number_and_integer_fields_check_only_their_type():
    assert number_field(3, "scale") == 3.0
    with pytest.raises(ValueError, match="scale must be a finite number"):
        number_field(float("inf"), "scale")
    assert int_field(-5, "offset", minimum=None, maximum=None) == -5
    with pytest.raises(ValueError, match="offset must be an integer"):
        int_field(1.0, "offset", minimum=None, maximum=None)
    with pytest.raises(ValueError, match="count must be at most 3"):
        int_field(4, "count", minimum=None, maximum=3)


def test_a_boolean_field_without_a_default_requires_a_value():
    assert bool_field(None, "flag") is False
    with pytest.raises(ValueError, match="flag must be a boolean"):
        bool_field(None, "flag", default=None)


def test_seed_fields_read_integers_digits_and_random_alike():
    assert seed_field(" 42 ", "seed", maximum=255) == 42
    assert 0 <= seed_field(" Random", "seed", maximum=255, allow_random=True) <= 255
    for value in ("random", -1, 256, True, 1.0, "0x10"):
        with pytest.raises(ValueError, match="seed must be an unsigned 8-bit integer"):
            seed_field(value, "seed", maximum=255)


def test_identifier_fields_take_ascii_letters_digits_dashes_and_underscores():
    assert identifier_field("a-b_1", "id") == "a-b_1"
    for value in ("", "a b", "é", "a/b", None, "x" * 9):
        with pytest.raises(Invalid, match="id is invalid"):
            identifier_field(value, "id", 8, error=Invalid)
