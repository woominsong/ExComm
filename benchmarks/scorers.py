# Copyright 2025 ZTE Corporation.
# All Rights Reserved.
#
#    Licensed under the Apache License, Version 2.0 (the "License"); you may
#    not use this file except in compliance with the License. You may obtain
#    a copy of the License at
#
#         http://www.apache.org/licenses/LICENSE-2.0
#
#    Unless required by applicable law or agreed to in writing, software
#    distributed under the License is distributed on an "AS IS" BASIS, WITHOUT
#    WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the
#    License for the specific language governing permissions and limitations
#    under the License.

"""Answer scorers: the official GAIA scorer and an AIME integer-match scorer."""

import re
import string
from logging import getLogger
from typing import Any, Tuple

logger = getLogger(__name__)


def normalize_number_str(number_str: str) -> float:
    # we replacex these common units and commas to allow
    # conversion to float
    for char in ["$", "%", ","]:
        number_str = number_str.replace(char, "")
    try:
        return float(number_str)
    except ValueError:
        logger.warning(f"String {number_str} cannot be normalized to number str.")
        return float("inf")


def split_string(
    s: str,
    char_list: list[str] = [",", ";"],
) -> list[str]:
    pattern = f"[{''.join(char_list)}]"
    return re.split(pattern, s)


def question_scorer(
    model_answer: str,
    ground_truth: str,
) -> tuple[bool, str]:
    def is_float(element: Any) -> bool:
        try:
            float(element)
            return True
        except ValueError:
            return False

    # if gt is a number
    if is_float(ground_truth):
        normalized_answer = normalize_number_str(model_answer)
        return (
            normalized_answer == float(ground_truth),
            f"Evaluated {model_answer} as a number.",
        )

    # if gt is a list
    elif any(char in ground_truth for char in [",", ";"]):
        # question with the fish: normalization removes punct
        gt_elems = split_string(ground_truth)
        ma_elems = split_string(model_answer)

        # check length is the same
        if len(gt_elems) != len(ma_elems):
            return (
                False,
                f"Evaluated {model_answer} as a comma separated list, returned False because lists have different lenghts.",
            )

        # compare each element as float or str
        comparisons = []
        for ma_elem, gt_elem in zip(ma_elems, gt_elems):
            if is_float(gt_elem):
                normalized_ma_elem = normalize_number_str(ma_elem)
                comparisons.append(normalized_ma_elem == float(gt_elem))
            else:
                # we do not remove punct since comparisons can include punct
                comparisons.append(
                    normalize_str(ma_elem, remove_punct=False)
                    == normalize_str(gt_elem, remove_punct=False)
                )
        return all(comparisons), f"Evaluated {model_answer} as a comma separated list."

    # if gt is a str
    else:
        return (
            normalize_str(model_answer) == normalize_str(ground_truth),
            f"Evaluated {model_answer} as a string.",
        )


def normalize_str(input_str: str, remove_punct: bool = True) -> str:
    """
    Normalize a string by:
    - Removing all white spaces
    - Optionally removing punctuation (if remove_punct is True)
    - Converting to lowercase
    Parameters:
    - input_str: str, the string to normalize
    - remove_punct: bool, whether to remove punctuation (default: True)
    Returns:
    - str, the normalized string
    """  # noqa
    # Remove all white spaces. Required e.g for seagull vs. sea gull
    no_spaces = re.sub(r"\s", "", input_str)

    # Remove punctuation, if specified.
    if remove_punct:
        translator = str.maketrans("", "", string.punctuation)
        return no_spaces.lower().translate(translator)
    else:
        return no_spaces.lower()


def aime_scorer(model_answer: str, ground_truth: str) -> Tuple[bool, str]:
    """
    Score AIME 2025 answers.
    
    AIME answers are integers from 0 to 999.
    Extracts the last integer from model answer and compares to ground truth.
    
    Returns:
        (score, explanation) where score is True/False
    """
    # Extract integers from the model answer
    # Look for patterns like "The answer is 42" or just standalone numbers
    patterns = [
        r'answer\s+is\s+(\d+)',
        r'answer:\s*(\d+)',
        r'\*\*(\d+)\*\*',  # Bold markdown
        r'(\d+)$',  # Last number in the string
        r'(\d+)',  # Any number
    ]
    
    extracted = None
    for pattern in patterns:
        matches = re.findall(pattern, model_answer, re.IGNORECASE)
        if matches:
            extracted = matches[-1]  # Take the last match
            break
    
    if extracted is None:
        return False, "No integer found in model answer"
    
    try:
        model_int = int(extracted)
        gt_int = int(ground_truth.strip())
        
        # AIME answers must be 0-999
        if not (0 <= model_int <= 999):
            return False, f"Extracted {model_int} is outside valid range 0-999"
        
        is_correct = model_int == gt_int
        return is_correct, f"Extracted {model_int}, ground truth is {gt_int}"
    
    except ValueError:
        return False, f"Could not parse integers: extracted={extracted}, gt={ground_truth}"


def score(benchmark: str, model_answer: str, ground_truth: str) -> float:
    """Return 1.0 if ``model_answer`` is correct for ``benchmark``, else 0.0."""
    try:
        if benchmark == "gaia":
            correct = question_scorer(model_answer, ground_truth)
        else:
            correct = aime_scorer(model_answer, ground_truth)
        if isinstance(correct, tuple):
            correct = correct[0]
        return float(bool(correct))
    except Exception:
        return 1.0 if str(model_answer).strip() == str(ground_truth).strip() else 0.0
