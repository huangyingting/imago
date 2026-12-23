import pytest

from imago.fields import number_field, text_field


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
