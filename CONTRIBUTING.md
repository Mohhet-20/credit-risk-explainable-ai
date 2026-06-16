# Contributing

Thank you for your interest in improving the Credit Risk ML System.

## Getting Started
1. Fork the repository.
2. Create a feature branch from `main`.
3. Install dependencies:
   ```bash
   python -m venv .venv
   .venv\Scripts\activate  # Windows
   pip install -r requirements.txt
   ```

## Coding Standards
- Use clear, consistent variable names.
- Keep functions small and focused.
- Add comments for non-obvious logic.
- Prefer standard Python libraries and follow PEP 8 style.

## Testing
- Add tests for new functionality under `tests/`.
- Run tests locally with:
  ```bash
  pytest
  ```

## Branching
- Use feature branches for new work.
- Keep branch names descriptive: `feature/api-endpoint`, `fix/model-loading`, etc.

## Pull Requests
- Include a summary of changes.
- Reference related issues or tickets.
- Ensure all tests pass before creating a pull request.
