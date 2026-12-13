"""Provider-facing instructions for conservative search query advisories."""

SEARCH_ADVISORY_SCHEMA = """
Return one JSON object matching InterpretationResult exactly. Its only fields are
status, interpreted_query, clarification, unsupported_terms, and diagnostics.
The selected camera/video/time scope must be preserved exactly. Do not add
attribute assertions that the user did not state. Return needs_clarification
with the unresolved terms whenever any clause is ambiguous or unsupported.
The request contains no records, images, media paths, or environment values.
""".strip()

