from langchain.agents.middleware import PIIMiddleware
from src.guardrails.config import BUILTIN_PII_TYPES, CUSTOM_PII_DETECTORS, CUSTOM_PII_TYPES

def build_pii_middleware(apply_to_input = True, apply_to_output = True,):
    middleware = []

    # Built-in PII detectors
    for pii_type, strategy in BUILTIN_PII_TYPES.items():
        middleware.append(
            PIIMiddleware(
                pii_type,
                strategy=strategy,
                apply_to_input=apply_to_input,
                apply_to_output=apply_to_output,
            )
        )

    # Custom PII detectors
    for pii_type, strategy in CUSTOM_PII_TYPES.items():
        middleware.append(
            PIIMiddleware(
                pii_type,
                detector=CUSTOM_PII_DETECTORS[pii_type],
                strategy=strategy,
                apply_to_input=apply_to_input,
                apply_to_output=apply_to_output,
            )
        )

    return middleware