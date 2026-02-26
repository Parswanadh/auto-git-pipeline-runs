from typing import Dict, List, Optional, Tuple
from abc import ABC, abstractmethod
import logging
from .embeddings import FewShotEmbeddings  # From requirements.txt
from .verifier import SMTVerifier  # From requirements.txt

logger = logging.getLogger(__name__)

class Adapter(ABC):
    """Abstract base class for bias-aware LLM patch framework adapter."""
    
    @abstractmethod
    def __init__(self, embeddings: FewShotEmbdings, verifier: SMTVerifier):
        """Initialize adapter with embeddings and verifier."""
        self.embeddings = embeddings
        self.verifier = verifier
        self.feedback_templates: Dict[str, List[str]] = {}
        self.feedback_log: List[Tuple[str, bool, str]] = []
        
    @abstractmethod
    def process_feedback(self, code: str, vulnerability_type: str, patch_success: bool, rationale: str) -> None:
        """Log feedback and update templates."""
        raise NotImplementedError

    @abstractmethod
    def generate_adjusted_prompt(self, context: str, vulnerability_type: str, patch_success: bool) -> str:
        """Generate prompt with bias mitigation adjustments."""
        raise NotImplementedError

class BiasAwareAdapter(Adapter):
    """Bias-aware adapter for LLM prompt generation with feedback-driven tuning."""
    
    def __init__(self, embeddings: FewShotEmbeddings, verifier: SMTVerifier):
        """Initialize adapter with embeddings and verifier."""
        super().__init__(embeddings, verifier)
        self.default_templates = {
            "XSS": [
                "Generate secure JavaScript output sanitization code that prevents XSS attacks.",
                "Include explicit type checks for user input in HTML contexts.",
                "Add CSRF token validation for state-changing operations."
            ],
            "SQLI": [
                "Generate parameterized SQL queries with explicit input sanitization.",
                "Include context-aware query builder patterns that prevent injection.",
                "Add explicit input validation for numeric/string fields."
            ]
        }
        
    def process_feedback(self, code: str, vulnerability_type: str, patch_success: bool, rationale: str) -> None:
        """Log feedback and update templates."""
        self.feedback_log.append((code, patch_success, rationale))
        if not patch_success:
            logger.warning(f"False negative for {vulnerability_type}: {rationale}")
            if vulnerability_type not in self.feedback_templates:
                self.feedback_templates[vulnerability_type] = self.default_templates.get(vulnerability_type, [])
            self.feedback_templates[vulnerability_type].append(rationale)
            
    def generate_adjusted_prompt(self, context: str, vulnerability_type: str, patch_success: bool) -> str:
        """Generate prompt with bias mitigation adjustments."""
        template = self.default_templates.get(vulnerability_type, [])
        if vulnerability_type in self.feedback_templates and self.feedback_templates[vulnerability_type]:
            template.extend(self.feedback_templates[vulnerability_type])
        prompt = f"Generate minimal security patch for {vulnerability_type} in:\n{context}\n\nPatch rationale:\n"
        prompt += "\n".join(template)
        return prompt