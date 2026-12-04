from typing import Callable, Type, Any, Union, List, Dict, Optional, get_origin, get_args
import json
import inspect
from functools import wraps
from inspect import signature

# Names available when evaluating type annotations parsed from docstrings, e.g. "steps (List[str]): ..."
_DOCSTRING_TYPE_NAMESPACE = {
    "Any": Any, "Callable": Callable, "Dict": Dict, "List": List, "Optional": Optional, "Type": Type, "Union": Union,
}

class FormatCheckError(Exception):
    """Exception raised when input format check fails"""
    pass
# Supported automatic conversions:
#   str -> dict (json.loads)
#   str -> list (json.loads)
#   str -> int
#   str -> float
#   Any -> str

def format_check(input_types: dict = None):
    """
    Decorator to check function input types.
    If input_types is not provided, will try to parse it from the docstring.

    Args:
        input_types: Dictionary of parameter names to expected types
    """
    def decorator(func: Callable):
        # Use nonlocal to access outer scope variables
        nonlocal input_types

        # Parse docstring if input_types not provided
        if input_types is None:
            input_types = parse_docstring(func.__doc__ or "")
            print(f"[FormatCheck] Parsed input types from docstring: {input_types}")

        @wraps(func)
        def wrapper(*args, **kwargs):
            bound_args = _bind_and_check_inputs(func, input_types, args, kwargs)
            if isinstance(bound_args, str):
                return bound_args  # Return error message if input check failed
            return func(*bound_args.args, **bound_args.kwargs)
        return wrapper
    return decorator

def _bind_and_check_inputs(func: Callable, input_types: dict, args: tuple, kwargs: dict) -> inspect.BoundArguments:
    """Bind arguments and check input types"""
    sig = signature(func)
    try:
        bound_args = sig.bind(*args, **kwargs)
        bound_args.apply_defaults()
    except Exception as e:
        return f"Parameter binding failed: {str(e)}. Please check the number and type of parameters."

    if input_types:
        print(f"[FormatCheck] Checking input types for {func.__name__}")
        for param_name, expected_type in input_types.items():
            if param_name in bound_args.arguments:
                value = bound_args.arguments[param_name]

                # Handle Optional types (Union[T, None])
                origin = get_origin(expected_type)

                # If it's a Union (including Optional), extract the non-None type
                if origin is Union:
                    # Get all args and filter out NoneType
                    type_args = get_args(expected_type)
                    non_none_types = [t for t in type_args if t is not type(None)]

                    # Skip check if value is None and None is allowed
                    if value is None and type(None) in type_args:
                        print(f"[FormatCheck] Parameter '{param_name}' is None (allowed)")
                        continue

                    # Use the first non-None type for checking
                    if non_none_types:
                        expected_type = non_none_types[0]
                        actual_type = get_origin(expected_type) or expected_type
                    else:
                        continue
                else:
                    # Get the base type if it's a generic (e.g., List[str] -> list)
                    actual_type = get_origin(expected_type) or expected_type

                if not isinstance(value, actual_type):
                    print(f"[FormatCheck] Parameter '{param_name}' type mismatch: "
                          f"expected {expected_type}, got {type(value)}")
                    print(f"[FormatCheck] Attempting to convert parameter '{param_name}' "
                          f"from {type(value)} to {expected_type}")
                    try:
                        converted_value = convert_value(value, expected_type)
                        bound_args.arguments[param_name] = converted_value
                        print(f"[FormatCheck] Conversion successful for parameter '{param_name}'")
                    except FormatCheckError as e:
                        error_msg = (f"Parameter '{param_name}' type mismatch: expected {expected_type}, got {type(value)}. "
                                   f"Suggestion: Please provide a value of type {expected_type}, or ensure the input can be automatically converted.")
                        return error_msg
                else:
                    print(f"[FormatCheck] Parameter '{param_name}' type check passed: {expected_type}")
    return bound_args

def convert_value(value, expected_type):
    """Attempt to convert value to expected type if possible"""
    try:
        # Get the base type if it's a generic (e.g., List[str] -> list)
        actual_type = get_origin(expected_type) or expected_type

        # Handle convertible types
        if actual_type is dict and isinstance(value, str):
            print(f"[FormatCheck] Converting string to dict using json.loads")
            return json.loads(value)
        elif actual_type is list and isinstance(value, str):
            print(f"[FormatCheck] Converting string to list using json.loads")
            return json.loads(value)
        elif actual_type is int and isinstance(value, str):
            print(f"[FormatCheck] Converting string to int")
            return int(value)
        elif actual_type is float and isinstance(value, str):
            print(f"[FormatCheck] Converting string to float")
            return float(value)
        elif actual_type is str and not isinstance(value, str):
            print(f"[FormatCheck] Converting to string")
            return str(value)

        # The types do not match and cannot be converted
        if not isinstance(value, actual_type):
            raise FormatCheckError(f"Cannot convert {type(value)} to {expected_type}")

    except Exception as e:
        print(f"[FormatCheck] Conversion failed: {e}")
        raise FormatCheckError(
            f"Cannot convert {type(value)} to {expected_type}: {e}"
        )
    return value

def parse_docstring(doc: str) -> dict:
    """
    Parse function docstring to extract parameter types.

    Args:
        doc: Function docstring

    Returns:
        dict: Dictionary of parameter names to types
    """
    input_types = {}

    lines = doc.split('\n')
    for line in lines:
        line = line.strip()
        # Parse parameter types
        if line.startswith('Args:'):
            continue
        if line.startswith('Returns:'):
            break
        if ':' in line and '(' in line and ')' in line:
            param_name = line.split(':')[0].strip().split(' ')[0]
            type_str = line.split('(')[1].split(')')[0].strip()
            try:
                input_types[param_name] = eval(type_str, dict(_DOCSTRING_TYPE_NAMESPACE))
            except Exception:
                continue

    return input_types
