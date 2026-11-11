"""Soft completion length penalty."""


def overlong_penalty(token_length, *, threshold=512, ramp=256):
    if any(type(value) is not int for value in (token_length, threshold, ramp)):
        raise ValueError("Completion length, threshold and ramp must be integer token counts")
    if token_length < 0 or threshold < 0 or ramp <= 0:
        raise ValueError("Invalid completion length or penalty settings")
    return min(max(token_length - threshold, 0) / ramp, 1.0)
