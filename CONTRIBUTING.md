# Contributing to Tawuniya Risk Stratification

Thank you for your interest in contributing to this project! This document provides guidelines and instructions for contributing.

## Table of Contents

- [Code of Conduct](#code-of-conduct)
- [Getting Started](#getting-started)
- [How to Contribute](#how-to-contribute)
- [Development Setup](#development-setup)
- [Coding Standards](#coding-standards)
- [Pull Request Process](#pull-request-process)
- [Reporting Issues](#reporting-issues)

## Code of Conduct

This project adheres to a Code of Conduct. By participating, you are expected to uphold this code. Please report unacceptable behavior to the project maintainers.

### Our Standards

- Be respectful and inclusive
- Welcome newcomers and help them learn
- Focus on constructive feedback
- Accept responsibility for mistakes
- Prioritize the community's best interests

## Getting Started

1. **Fork the repository** on GitHub
2. **Clone your fork** locally:
   ```bash
   git clone https://github.com/YOUR_USERNAME/tawuniya-risk-stratification.git
   cd tawuniya-risk-stratification
   ```
3. **Set up the development environment** (see below)
4. **Create a branch** for your changes:
   ```bash
   git checkout -b feature/your-feature-name
   ```

## Development Setup

### Prerequisites

- Python 3.10+
- Docker and Docker Compose
- Git

### Installation

```bash
# Create virtual environment
python -m venv venv
source venv/bin/activate  # Linux/Mac
venv\Scripts\activate     # Windows

# Install dependencies
pip install -r requirements.txt
pip install -r requirements-dev.txt  # Development dependencies

# Start Docker services
docker-compose up -d

# Run tests to verify setup
pytest tests/ -v
```

## How to Contribute

### Types of Contributions

1. **Bug Fixes**: Fix issues in the codebase
2. **Features**: Add new functionality
3. **Documentation**: Improve or add documentation
4. **Tests**: Add or improve test coverage
5. **Performance**: Optimize existing code

### Areas Needing Help

- [ ] Additional fairness metrics
- [ ] Model interpretability improvements
- [ ] API performance optimization
- [ ] Documentation translations (Arabic)
- [ ] Additional synthetic data generators

## Coding Standards

### Python Style

- Follow [PEP 8](https://pep8.org/) style guide
- Use [Black](https://black.readthedocs.io/) for formatting
- Use [Flake8](https://flake8.pycqa.org/) for linting
- Maximum line length: 100 characters

### Code Quality

```bash
# Format code
black src/ api/ scripts/ tests/

# Check linting
flake8 src/ api/ scripts/ --max-line-length=100

# Run type checking (optional)
mypy src/ api/
```

### Documentation

- Use Google-style docstrings
- Document all public functions and classes
- Include type hints

```python
def predict_risk(patient_features: dict) -> float:
    """Predict risk score for a patient.
    
    Args:
        patient_features: Dictionary of patient features.
        
    Returns:
        Risk score between 0 and 1.
        
    Raises:
        ValueError: If required features are missing.
    """
    pass
```

### Testing

- Write tests for all new features
- Maintain test coverage above 80%
- Use pytest for testing

```bash
# Run all tests
pytest tests/ -v

# Run with coverage
pytest tests/ --cov=src --cov-report=html
```

## Pull Request Process

### Before Submitting

1. **Update documentation** if needed
2. **Add tests** for new functionality
3. **Run the test suite** and ensure all tests pass
4. **Format your code** with Black
5. **Update CHANGELOG.md** if applicable

### Submitting a PR

1. Push your branch to your fork
2. Open a Pull Request against the `main` branch
3. Fill out the PR template completely
4. Link any related issues

### PR Template

```markdown
## Description
[Describe your changes]

## Type of Change
- [ ] Bug fix
- [ ] New feature
- [ ] Documentation update
- [ ] Performance improvement

## Testing
- [ ] Tests added/updated
- [ ] All tests passing

## Checklist
- [ ] Code follows style guidelines
- [ ] Self-review completed
- [ ] Documentation updated
```

### Review Process

1. Maintainers will review your PR
2. Address any requested changes
3. Once approved, your PR will be merged

## Reporting Issues

### Bug Reports

Include:
- Clear description of the bug
- Steps to reproduce
- Expected vs actual behavior
- Environment details (OS, Python version, etc.)
- Error messages/logs

### Feature Requests

Include:
- Clear description of the feature
- Use case / motivation
- Proposed implementation (if any)

### Issue Template

```markdown
## Description
[Clear description of the issue]

## Steps to Reproduce
1. Step 1
2. Step 2
3. ...

## Expected Behavior
[What should happen]

## Actual Behavior
[What actually happens]

## Environment
- OS: [e.g., Windows 11]
- Python: [e.g., 3.10.5]
- Docker: [e.g., 20.10.17]
```

## Questions?

Feel free to open an issue for any questions about contributing.

---

Thank you for contributing! 🙏
