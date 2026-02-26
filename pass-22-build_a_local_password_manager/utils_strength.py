import re
from typing import Dict, List

class PasswordStrengthAnalyzer:
    """
    Analyzes the strength of a password and provides a numeric score along with
    actionable suggestions for improvement.

    The scoring algorithm follows the specification:
      * Base score = length * 0.3
      * +10 points for each character category present (uppercase, lowercase,
        digit, symbol)
      * -5 points for each occurrence of a repeated character sequence of
        length 3 or more
    The resulting score is rounded to the nearest integer and returned together
    with a list of suggestions.
    """

    def __init__(self) -> None:
        """
        Initialise the analyzer. No configuration is required at this time.
        """
        pass

    def analyze(self, password: str) -> Dict[str, object]:
        """
        Evaluate the strength of ``password`` and return a dictionary containing
        the computed score and a list of improvement suggestions.

        Parameters
        ----------
        password: str
            The password to be analysed.

        Returns
        -------
        dict
            ``{'score': int, 'suggestions': list[str]}`` where ``score`` is the
            numeric strength score and ``suggestions`` are human-readable hints.
        """
        if not isinstance(password, str):
            raise TypeError("Password must be a string.")

        # ------------------------------------------------------------------
        # 1. Determine which character categories are present.
        # ------------------------------------------------------------------
        categories = {
            "uppercase": any(ch.isupper() for ch in password),
            "lowercase": any(ch.islower() for ch in password),
            "digits": any(ch.isdigit() for ch in password),
            "symbols": any(not ch.isalnum() for ch in password),
        }

        # ------------------------------------------------------------------
        # 2. Compute the base score (length * 0.3) and add category bonuses.
        # ------------------------------------------------------------------
        base_score = len(password) * 0.3
        category_bonus = sum(10 for present in categories.values() if present)
        score = base_score + category_bonus

        # ------------------------------------------------------------------
        # 3. Detect repeated character sequences of length >= 3 and penalise.
        # ------------------------------------------------------------------
        repeated_sequences = re.findall(r"(.)\1{2,}", password)
        penalty = 5 * len(repeated_sequences)
        score -= penalty

        # ------------------------------------------------------------------
        # 4. Generate suggestions based on missing categories, length, and
        #    repetitions.
        # ------------------------------------------------------------------
        suggestions = []

        if not categories["uppercase"]:
            suggestions.append("add uppercase letters")
        if not categories["lowercase"]:
            suggestions.append("add lowercase letters")
        if not categories["digits"]:
            suggestions.append("add digits")
        if not categories["symbols"]:
            suggestions.append("add symbols")
        if len(password) < 12:
            suggestions.append("increase length")

        # Remove duplicate suggestions while preserving order
        seen = set()
        unique_suggestions = []
        for s in suggestions:
            if s not in seen:
                seen.add(s)
                unique_suggestions.append(s)

        # ------------------------------------------------------------------
        # 5. Return the final result.
        # ------------------------------------------------------------------
        return {
            "score": round(score),
            "suggestions": unique_suggestions,
        }